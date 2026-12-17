use super::*;
use crate::ingest::{Metadata, prepare};
use axum::extract::{FromRequest, Multipart};
use base64::{Engine, engine::general_purpose::STANDARD};

const MAX_BYTES: usize = 32 * 1024 * 1024;
struct File {
    bytes: Vec<u8>,
    filename: Option<String>,
    preview: Option<Vec<u8>>,
}

#[derive(Deserialize)]
struct Encoded {
    image: String,
    preview: Option<String>,
    #[serde(flatten)]
    meta: Metadata,
}
fn decode(x: String) -> Api<Vec<u8>> {
    let base = x.split_once(";base64,").map_or(x.as_str(), |(_, s)| s);
    STANDARD.decode(base).map_err(ApiError::bad)
}
fn multipart_error(e: axum::extract::multipart::MultipartError) -> ApiError {
    ApiError(e.status(), e.body_text())
}

async fn form(mut data: Multipart) -> Api<(Vec<File>, Metadata)> {
    let mut files: Vec<File> = vec![];
    let mut fields = serde_json::Map::new();
    let mut tags = Vec::new();
    while let Some(part) = data.next_field().await.map_err(multipart_error)? {
        let key = part.name().unwrap_or_default().to_string();
        let filename = part.file_name().map(str::to_owned);
        match key.as_str() {
            "image" | "images" => files.push(File {
                bytes: part.bytes().await.map_err(multipart_error)?.to_vec(),
                filename,
                preview: None,
            }),
            "preview" => {
                let file = files
                    .last_mut()
                    .ok_or_else(|| ApiError::bad("请在 image 后附上 preview"))?;
                file.preview = Some(part.bytes().await.map_err(multipart_error)?.to_vec());
            }
            _ => {
                let text = part.text().await.map_err(multipart_error)?;
                let value = match key.as_str() {
                    "trigger_llm_analysis" => Value::Bool(text.parse().map_err(ApiError::bad)?),
                    "tags" => {
                        if text.trim_start().starts_with('[') {
                            tags.extend(
                                serde_json::from_str::<Vec<String>>(&text)
                                    .map_err(ApiError::bad)?,
                            );
                        } else {
                            tags.extend(text.split(',').map(|x| x.trim().to_owned()));
                        }
                        Value::Null
                    }
                    _ => Value::String(text),
                };
                fields.insert(key, value);
            }
        }
    }
    if fields.contains_key("tags") {
        fields.insert("tags".into(), json!(tags));
    }
    Ok((
        files,
        serde_json::from_value(Value::Object(fields)).map_err(ApiError::bad)?,
    ))
}

pub(super) async fn ingest(State(s): State<SyncServer>, req: Request) -> Api<Json<Value>> {
    let allow_update_existing = req
        .extensions()
        .get::<Device>()
        .is_none_or(|d| !is_review_only_device(d));
    let permit = s
        .decode
        .clone()
        .acquire_owned()
        .await
        .expect("服务期间信号量常开");
    let (files, meta) = if req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
        .is_some_and(|v| v.starts_with("multipart/form-data"))
    {
        form(
            Multipart::from_request(req, &s)
                .await
                .map_err(ApiError::bad)?,
        )
        .await?
    } else {
        let Json(body) = Json::<Encoded>::from_request(req, &s)
            .await
            .map_err(|e| ApiError(e.status(), e.body_text()))?;
        (
            vec![File {
                bytes: decode(body.image)?,
                filename: None,
                preview: body.preview.map(decode).transpose()?,
            }],
            body.meta,
        )
    };
    if files.is_empty() {
        return Err(ApiError::bad("请添加图片"));
    }
    if files.iter().any(|f| {
        f.bytes.len() > MAX_BYTES || f.preview.as_ref().is_some_and(|x| x.len() > MAX_BYTES)
    }) {
        return Err(ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            "单张图片不能超过 32 MiB".into(),
        ));
    }
    let store = s.store.clone();
    let notify = s.notify.clone();
    let analyzer = s.analyzer.is_some();
    let results = blocking(move || -> Result<Vec<Receipt>> {
        let _permit = permit;
        let mut out = Vec::new();
        for file in files {
            let mut m = meta.clone();
            m.filename = m.filename.or(file.filename);
            let image = prepare(file.bytes, file.preview.as_deref())?;
            let mut receipt = store.ingest_with_policy(image, m, allow_update_existing)?;
            // 有分析钩子才算真的排上了；没有就是延后，等电脑端接上再分析
            receipt.llm_analysis_deferred = receipt.llm_analysis_queued && !analyzer;
            receipt.llm_analysis_queued &= analyzer;
            if receipt.llm_analysis_queued {
                notify.notify_one();
            }
            out.push(receipt);
        }
        Ok(out)
    })
    .await?;
    Ok(Json(if results.len() == 1 {
        json!(results[0])
    } else {
        json!({"items":results})
    }))
}
