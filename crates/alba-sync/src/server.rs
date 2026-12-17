//! 同源分享页与原生客户端共用 HTTP API。
mod uploads;
use crate::{
    blocking,
    ingest::Patch,
    now,
    pairing::{Device, PairError, PairingStore},
    store::*,
};
use alba_model::{AlbaError, Result, SceneBucket};
use axum::{
    Extension, Json, Router,
    extract::{ConnectInfo, DefaultBodyLimit, Path, Query, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, patch, post},
};
use rand::seq::SliceRandom;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    future::Future,
    net::SocketAddr,
    sync::{Arc, Mutex},
};
use tokio::{
    net::TcpListener,
    sync::{Notify, Semaphore},
};
use tower_http::cors::CorsLayer;

type Api<T> = Result<T, ApiError>;
struct ApiError(StatusCode, String);
impl ApiError {
    fn bad(e: impl ToString) -> Self {
        Self(StatusCode::BAD_REQUEST, e.to_string())
    }
}
impl From<AlbaError> for ApiError {
    fn from(e: AlbaError) -> Self {
        Self(
            match e {
                AlbaError::NotFound(_) => StatusCode::NOT_FOUND,
                AlbaError::Decode(_) | AlbaError::Unsupported(_) => {
                    StatusCode::UNPROCESSABLE_ENTITY
                }
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            },
            e.to_string(),
        )
    }
}
impl From<PairError> for ApiError {
    fn from(e: PairError) -> Self {
        Self(
            match e {
                PairError::Disabled => StatusCode::FORBIDDEN,
                PairError::Invalid => StatusCode::UNAUTHORIZED,
                PairError::Limited => StatusCode::TOO_MANY_REQUESTS,
                PairError::Storage(e) => return e.into(),
            },
            e.to_string(),
        )
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error":self.1}))).into_response()
    }
}

/// 每个实例拥有一套配对窗口、一个存储后端和最多一个分析消费者。
#[derive(Clone)]
pub struct SyncServer {
    name: Arc<str>,
    pair: Arc<Mutex<PairingStore>>,
    store: Arc<dyn SyncStore>,
    analyzer: Option<Arc<dyn StyleAnalyzerHook>>,
    command_hook: Option<Arc<dyn StudioCommandHook>>,
    notify: Arc<Notify>,
    cmd_notify: Arc<Notify>,
    decode: Arc<Semaphore>,
    prefix: String,
    local_admin: bool,
    origins: Vec<HeaderValue>,
}
impl SyncServer {
    pub fn new(name: impl Into<Arc<str>>, pair: PairingStore, store: Arc<dyn SyncStore>) -> Self {
        Self {
            name: name.into(),
            pair: Arc::new(Mutex::new(pair)),
            store,
            analyzer: None,
            command_hook: None,
            notify: Arc::new(Notify::new()),
            cmd_notify: Arc::new(Notify::new()),
            decode: Arc::new(Semaphore::new(2)),
            prefix: String::new(),
            local_admin: true,
            origins: Vec::new(),
        }
    }
    /// 获取共享配对管理器（供桌面宿主 UI 直接签发配对码、查设备、吊销令牌）。
    pub fn pairing_handle(&self) -> Arc<Mutex<PairingStore>> {
        Arc::clone(&self.pair)
    }
    /// 获取共享同步存储（供桌面宿主 UI 实时读取手机投喂灵感）。
    pub fn store(&self) -> Arc<dyn SyncStore> {
        Arc::clone(&self.store)
    }
    pub fn with_analyzer(mut self, a: Arc<dyn StyleAnalyzerHook>) -> Self {
        self.analyzer = Some(a);
        self
    }
    /// 注入手机遥控指令处理器（如桌面端 3090 异步重算单张、套用灵感、或启动千图千面批修）。
    pub fn with_command_hook(mut self, h: Arc<dyn StudioCommandHook>) -> Self {
        self.command_hook = Some(h);
        self
    }
    /// 代理保留前缀时使用，剥离前缀时传空串。代理模式禁用免令牌管理。
    pub fn behind_proxy(mut self, prefix: &str) -> Self {
        self.prefix = prefix.trim_matches('/').to_owned();
        self.local_admin = false;
        self
    }
    /// 默认仅同源。桌面 WebView 可额外指定可信来源。
    pub fn allow_origin(mut self, origin: HeaderValue) -> Self {
        self.origins.push(origin);
        self
    }
    async fn pairing<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut PairingStore) -> Api<T> + Send + 'static,
    ) -> Api<T> {
        let pair = self.pair.clone();
        blocking(move || f(&mut pair.lock().expect("配对事务异常退出"))).await
    }
    async fn db<T: Send + 'static>(
        &self,
        f: impl FnOnce(&dyn SyncStore) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let store = self.store.clone();
        blocking(move || f(store.as_ref())).await
    }
    async fn worker(&self) -> Result<()> {
        let Some(hook) = &self.analyzer else {
            return std::future::pending().await;
        };
        loop {
            if let Some(input) = self.db(|db| db.take_job()).await? {
                let outcome = hook.analyze(&input.item, &input.original).await;
                self.db(move |db| db.finish_job(&input.job_id, outcome))
                    .await?;
            } else {
                self.notify.notified().await;
            }
        }
    }
    async fn command_worker(&self) -> Result<()> {
        let Some(hook) = &self.command_hook else {
            return std::future::pending().await;
        };
        loop {
            if let Some(cmd) = self.db(|db| db.take_command()).await? {
                let id = cmd.id.clone();
                let outcome = hook.execute_report(&cmd).await;
                self.db(move |db| db.finish_command_report(&id, outcome))
                    .await?;
            } else {
                self.cmd_notify.notified().await;
            }
        }
    }
    fn router(&self) -> Router {
        let managed = Router::new()
            .route("/api/device-pair/state", get(state).post(enable))
            .route("/api/device-pair/code", post(code))
            .route("/api/v1/pairing/code", post(code))
            .route("/api/v1/devices/{id}/scopes", patch(update_scopes))
            .route("/api/device-pair/revoke", post(revoke))
            .route_layer(middleware::from_fn_with_state(self.clone(), admin));
        let private = Router::new()
            .route("/api/device-pair/ping", get(ping))
            .route(
                "/api/inspirations/ingest",
                post(uploads::ingest).layer(DefaultBodyLimit::max(90 * 1024 * 1024)),
            )
            .route("/api/inspirations", get(list))
            .route("/api/inspirations/{id}/thumb", get(thumb))
            .route("/api/inspirations/{id}", patch(edit).delete(trash))
            .route("/api/inspirations/{id}/restore", post(restore))
            .route("/api/taste/duel", get(duel))
            .route("/api/taste/vote", post(vote))
            .route("/api/jobs", get(jobs))
            .route("/api/gallery/recent", get(recent))
            .route("/api/gallery/{id}/thumb", get(gallery_thumb))
            .route("/api/studio/review", post(studio_review))
            .route(
                "/api/v1/commands",
                get(studio_commands).post(studio_command),
            )
            .route("/api/studio/command", post(studio_command))
            .route("/api/studio/commands", get(studio_commands))
            .route("/api/inspirations/pending", get(pending_inspirations))
            .route(
                "/api/inspirations/pending/{id}/ack",
                post(ack_pending_inspiration),
            )
            .route("/api/studio/reviews/pending", get(pending_reviews))
            .route("/api/v1/pending-reviews", get(pending_reviews))
            .route("/api/v1/pending-reviews/{id}/ack", post(ack_pending_review))
            .route(
                "/api/studio/reviews/pending/{id}/ack",
                post(ack_pending_review),
            )
            .route_layer(middleware::from_fn_with_state(self.clone(), auth));
        let cors = CorsLayer::new()
            .allow_origin(self.origins.clone())
            .allow_methods([Method::GET, Method::POST, Method::PATCH, Method::DELETE])
            .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE]);
        let routes = Router::new()
            .merge(private)
            .merge(managed)
            .route("/api/health", get(health))
            .route("/api/device-pair/exchange", post(exchange))
            .route("/share", get(share))
            .route("/share/", get(share))
            .layer(cors)
            .layer(middleware::map_response(|mut r: Response| async move {
                r.headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                r
            }))
            .with_state(self.clone());
        if self.prefix.is_empty() {
            routes
        } else {
            Router::new().nest(&format!("/{}", self.prefix), routes)
        }
    }
    /// 停止监听时同时停止工作循环，未完成分析可在下次启动时继续。
    pub async fn serve(
        self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> Result<()> {
        let http = axum::serve(
            listener,
            self.router()
                .into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown);
        tokio::select! {
            r = http => r.map_err(|e| AlbaError::io("HTTP", e)),
            r = self.worker() => r,
            r = self.command_worker() => r,
        }
    }
}
fn bearer(h: &HeaderMap) -> Api<&str> {
    h.get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, v)| v)
        .ok_or_else(unauthorized)
}
fn unauthorized() -> ApiError {
    ApiError(StatusCode::UNAUTHORIZED, "设备未配对或已被吊销".into())
}
fn verified(s: &SyncServer, h: &HeaderMap) -> Api<Device> {
    s.pair
        .lock()
        .expect("配对事务异常退出")
        .verify(bearer(h)?)
        .ok_or_else(unauthorized)
}
pub(super) fn is_review_only_device(d: &Device) -> bool {
    !d.scopes.is_empty()
        && (d.scopes.iter().any(|s| s == "review_only")
            || !d
                .scopes
                .iter()
                .any(|s| matches!(s.as_str(), "write" | "commands" | "all")))
}
async fn auth(State(s): State<SyncServer>, mut r: Request, next: Next) -> Api<Response> {
    let d = verified(&s, r.headers())?;
    let path = r.uri().path();
    let review = path.ends_with("/studio/review")
        || path.ends_with("/taste/vote")
        || path.ends_with("/inspirations/ingest");
    if r.method() != Method::GET && !review && is_review_only_device(&d) {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "此设备仅限审片与发送新灵感，修改已有备注或远程修图需开启完整权限".into(),
        ));
    }
    r.extensions_mut().insert(d);
    Ok(next.run(r).await)
}
async fn admin(
    State(s): State<SyncServer>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    r: Request,
    next: Next,
) -> Api<Response> {
    let h = r.headers();
    let direct = s.local_admin
        && addr.ip().is_loopback()
        && h.get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<axum::http::uri::Authority>().ok())
            .is_some_and(|v| matches!(v.host(), "127.0.0.1" | "localhost" | "[::1]"))
        && !h.keys().any(|k| {
            matches!(
                k.as_str(),
                "forwarded" | "origin" | "x-real-ip" | "authorization"
            ) || k.as_str().starts_with("x-forwarded-")
        });
    if !direct && !verified(&s, h)?.admin {
        return Err(ApiError(StatusCode::FORBIDDEN, "需要管理设备".into()));
    }
    Ok(next.run(r).await)
}
async fn health(State(s): State<SyncServer>) -> Json<Value> {
    Json(
        json!({"ok":true,"app":"alba","version":env!("CARGO_PKG_VERSION"),"serverName":&*s.name,"protocolVersion":"0.1"}),
    )
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Exchange {
    code: String,
    #[serde(alias = "device_name")]
    device_name: String,
    platform: String,
}
async fn exchange(State(s): State<SyncServer>, Json(x): Json<Exchange>) -> Api<Json<Value>> {
    let grant = s
        .pairing(move |p| Ok(p.exchange(&x.code, &x.device_name, &x.platform)?))
        .await?;
    Ok(Json(
        json!({"ok":true,"deviceId":grant.device_id,"token":grant.token,"device":grant.device,"scopes":grant.device.scopes,"serverName":&*s.name,"protocolVersion":"0.1"}),
    ))
}
async fn ping(State(s): State<SyncServer>, Extension(d): Extension<Device>) -> Json<Value> {
    Json(json!({"ok":true,"serverName":&*s.name,"deviceId":d.id,"deviceName":d.name}))
}
async fn state(State(s): State<SyncServer>) -> Api<Json<crate::pairing::PairingState>> {
    s.pairing(|p| Ok(Json(p.state()))).await
}
#[derive(Deserialize)]
struct Enabled {
    enabled: bool,
}
async fn enable(State(s): State<SyncServer>, Json(x): Json<Enabled>) -> Api<Json<Value>> {
    s.pairing(move |p| {
        p.set_enabled(x.enabled)?;
        Ok(Json(json!({"enabled":p.enabled()})))
    })
    .await
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CodeRequest {
    #[serde(default)]
    scopes: Vec<String>,
}
#[derive(Deserialize)]
struct ScopeUpdate {
    scopes: Vec<String>,
}
async fn update_scopes(
    State(s): State<SyncServer>,
    Path(id): Path<String>,
    Json(x): Json<ScopeUpdate>,
) -> Api<Json<Device>> {
    s.pairing(move |p| Ok(Json(p.update_device_scopes(&id, x.scopes)?)))
        .await
}
async fn code(
    State(s): State<SyncServer>,
    body: Option<Json<CodeRequest>>,
) -> Api<Json<crate::pairing::PairingCode>> {
    let scopes = body.map(|x| x.0.scopes).unwrap_or_default();
    s.pairing(move |p| {
        Ok(Json(p.create_code_with_scopes(
            std::time::Duration::from_secs(300),
            scopes,
        )?))
    })
    .await
}
#[derive(Deserialize)]
struct Revoke {
    #[serde(rename = "deviceId", alias = "device_id")]
    device_id: String,
}
async fn revoke(State(s): State<SyncServer>, Json(x): Json<Revoke>) -> Api<Json<Device>> {
    s.pairing(move |p| Ok(Json(p.revoke(&x.device_id)?))).await
}
async fn list(State(s): State<SyncServer>, Query(f): Query<Filter>) -> Api<Json<Vec<Inspiration>>> {
    Ok(Json(s.db(move |db| db.list(f)).await?))
}
async fn thumb(State(s): State<SyncServer>, Path(id): Path<String>) -> Api<impl IntoResponse> {
    Ok((
        [(header::CONTENT_TYPE, "image/webp")],
        s.db(move |db| db.thumb(&id)).await?,
    ))
}
async fn edit(
    State(s): State<SyncServer>,
    Path(id): Path<String>,
    Json(p): Json<Patch>,
) -> Api<Json<Inspiration>> {
    Ok(Json(
        s.db(move |db| db.change(&id, Change::Patch(p))).await?,
    ))
}
async fn trash(State(s): State<SyncServer>, Path(id): Path<String>) -> Api<Json<Inspiration>> {
    Ok(Json(s.db(move |db| db.change(&id, Change::Trash)).await?))
}
async fn restore(State(s): State<SyncServer>, Path(id): Path<String>) -> Api<Json<Inspiration>> {
    Ok(Json(s.db(move |db| db.change(&id, Change::Restore)).await?))
}

#[derive(Deserialize)]
struct Duel {
    count: Option<usize>,
    scene: Option<String>,
}
async fn duel(State(s): State<SyncServer>, Query(query): Query<Duel>) -> Api<Json<Value>> {
    let count = query.count.unwrap_or(2);
    if !matches!(count, 2 | 4) {
        return Err(ApiError::bad("count 应为 2 或 4"));
    }
    let mut items = s
        .db(move |db| {
            db.list(Filter {
                scene: query.scene,
                ..Default::default()
            })
        })
        .await?;
    items.shuffle(&mut rand::thread_rng());
    let ids: Vec<_> = items.into_iter().take(count).map(|i| i.id).collect();
    Ok(Json(json!({"candidates":ids,"ready":ids.len()==count})))
}
#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    id: Option<String>,
    chosen: String,
    rejected: Vec<String>,
    scene: Option<SceneBucket>,
}
async fn vote(
    State(s): State<SyncServer>,
    Extension(d): Extension<Device>,
    Json(v): Json<Choice>,
) -> Api<Json<Vote>> {
    let vote = Vote {
        id: v
            .id
            .filter(|x| !x.trim().is_empty())
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
        device_id: d.id,
        chosen: v.chosen,
        rejected: v.rejected,
        scene: v.scene,
        created_at: now(),
        ..Default::default()
    };
    Ok(Json(s.db(move |db| db.vote(vote)).await?))
}
async fn jobs(State(s): State<SyncServer>) -> Api<Json<Value>> {
    Ok(Json(
        json!({"analyzer_connected":s.analyzer.is_some(),"jobs":s.db(|db|db.jobs()).await?}),
    ))
}
async fn pending_inspirations(State(s): State<SyncServer>) -> Api<Json<Vec<PendingInspiration>>> {
    Ok(Json(s.db(|db| db.list_pending_inspirations()).await?))
}
async fn ack_pending_inspiration(
    State(s): State<SyncServer>,
    Path(id): Path<String>,
) -> Api<Json<Value>> {
    let acked = s.db(move |db| db.ack_pending_inspiration(&id)).await?;
    Ok(Json(json!({ "acked": acked })))
}
async fn pending_reviews(State(s): State<SyncServer>) -> Api<Json<Vec<PendingReview>>> {
    Ok(Json(s.db(|db| db.list_pending_reviews()).await?))
}
#[derive(Deserialize)]
struct AckRevision {
    #[serde(alias = "expected_revision", alias = "expectedRevision")]
    revision: Option<u64>,
}
async fn ack_pending_review(
    State(s): State<SyncServer>,
    Path(id): Path<String>,
    Query(query): Query<AckRevision>,
    body: Option<Json<AckRevision>>,
) -> Api<Response> {
    let Some(rev) = body.and_then(|v| v.0.revision).or(query.revision) else {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"缺少必需字段 expected_revision","acked":false})),
        )
            .into_response());
    };
    let acked = s
        .db(move |db| db.ack_pending_review_with_revision(&id, Some(rev)))
        .await?;
    Ok(Json(json!({ "acked": acked })).into_response())
}
async fn recent(State(s): State<SyncServer>) -> Api<Json<Vec<GalleryEntry>>> {
    Ok(Json(s.db(|db| db.recent()).await?))
}
async fn gallery_thumb(
    State(s): State<SyncServer>,
    Path(id): Path<String>,
) -> Api<impl IntoResponse> {
    Ok((
        [(header::CONTENT_TYPE, "image/jpeg")],
        s.db(move |db| db.gallery_thumb(&id)).await?,
    ))
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReviewReq {
    #[serde(alias = "entry_id")]
    entry_id: String,
    rating: Option<u8>,
    flag: Option<i8>,
    #[serde(default, alias = "expected_revision")]
    expected_revision: Option<u64>,
}
async fn studio_review(
    State(s): State<SyncServer>,
    Extension(d): Extension<Device>,
    Json(req): Json<ReviewReq>,
) -> Api<Response> {
    if req.entry_id.trim().is_empty() {
        return Err(ApiError::bad("entryId 不能为空"));
    }
    let review = StudioReview {
        entry_id: req.entry_id,
        device_id: d.id,
        rating: req.rating,
        flag: req.flag,
        expected_revision: req.expected_revision,
        reviewed_at: now(),
        ..Default::default()
    };
    match s.db(move |db| db.review_gallery_checked(review)).await? {
        GalleryReviewResult::Updated(entry) => Ok((StatusCode::OK, Json(entry)).into_response()),
        GalleryReviewResult::Conflict(latest) => Ok((
            StatusCode::CONFLICT,
            Json(json!({
                "error": "电脑端已有更新的审片改动，已保留最新版本",
                "latest": latest,
            })),
        )
            .into_response()),
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CommandReq {
    command: String,
    #[serde(alias = "target_id")]
    target_id: Option<String>,
    #[serde(default)]
    prompt: String,
    persona: Option<String>,
    diversity: Option<f32>,
}
async fn studio_command(
    State(s): State<SyncServer>,
    Extension(d): Extension<Device>,
    Json(req): Json<CommandReq>,
) -> Api<Json<StudioCommand>> {
    let kind = req.command.trim().to_ascii_lowercase();
    if !matches!(
        kind.as_str(),
        "redevelop" | "apply_inspiration" | "hetero_batch"
    ) {
        return Err(ApiError::bad(format!("不支持的远程暗房指令：{kind}")));
    }
    let mut cmd = StudioCommand {
        id: uuid::Uuid::new_v4().to_string(),
        device_id: d.id,
        command: kind,
        target_id: req.target_id,
        prompt: req.prompt,
        persona: req.persona,
        diversity: req.diversity,
        status: "queued".into(),
        result_summary: None,
        created_at: now(),
        updated_at: now(),
        ..Default::default()
    };
    if let Some(hook) = s.command_hook.clone() {
        cmd = crate::blocking(move || -> Result<_> {
            cmd.snapshot = hook.snapshot(&cmd)?;
            Ok(cmd)
        })
        .await?;
    }
    let stored = s.db(move |db| db.enqueue_command(cmd)).await?;
    s.cmd_notify.notify_one();
    Ok(Json(stored))
}
#[derive(Deserialize)]
struct CommandQuery {
    limit: Option<usize>,
}
async fn studio_commands(
    State(s): State<SyncServer>,
    Query(q): Query<CommandQuery>,
) -> Api<Json<Vec<StudioCommand>>> {
    let limit = q.limit.unwrap_or(20);
    Ok(Json(s.db(move |db| db.list_commands(limit)).await?))
}
async fn share() -> Html<&'static str> {
    Html(include_str!("share.html"))
}
