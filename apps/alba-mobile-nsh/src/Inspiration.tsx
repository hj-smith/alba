import { Image, List, platform, Scroll, View } from "nsh";
import { analysis, recipe, thumb, type Inspiration, type Recipe } from "./protocol";
import { latest, queue, type Row as Entry } from "./queue";
import {
  activeId,
  assign,
  preference,
  busy,
  closeEdit,
  command,
  drafts,
  edit,
  editing,
  goto,
  library,
  note,
  pending,
  pick,
  preview,
  saveDraft,
  sending,
  session,
  skip,
  tags,
} from "./state";
import { Button, Label, Panel, Row, Field, Thumb, c } from "./ui";

function Editor() {
  return (
    <Panel>
      <If when={!editing()}>
        <Row>
          <Button grow active label="从相册选图" action={() => pick()} />
          <If when={platform.os === "ios" || platform.os === "android"}>
            <Button grow label="拍照" action={() => pick(true)} />
          </If>
        </Row>
      </If>
      <If
        when={drafts().length || editing()}
        else={<Label muted>遇见喜欢的光影，记下想保留的细节。不联网也能收下照片。</Label>}
      >
        <Label bold>{editing() ? "编辑灵感" : "待整理 · " + drafts().length + " 张"}</Label>
        <If when={editing()?.patch}>
          {(id) => <Thumb path={thumb("inspirations", id())} height={158} contain />}
        </If>
        <If when={preview()}>
          <Image src={preview()} style={{ height: 180, objectFit: "contain" }} />
        </If>
        <Field id="note" multi value={note} hint="你喜欢或希望避开什么？" />
        <Field id="tags" value={tags} hint="心情、风格标签，用逗号分隔" />
        <Row>
          <Button
            grow
            label="喜欢"
            active={preference() === "like" || preference() === "love"}
            action={() => preference.set("like")}
          />
          <Button
            grow
            label="避雷"
            active={preference() === "dislike"}
            action={() => preference.set("dislike")}
          />
        </Row>
        <Row>
          <Button
            label={editing() ? "取消" : "移除选图"}
            disabled={busy()}
            action={() => (editing() ? closeEdit() : skip())}
          />
          <Button
            grow
            active
            label={editing() ? "保存修改" : "存入灵感库"}
            disabled={busy()}
            action={saveDraft}
          />
        </Row>
      </If>
    </Panel>
  );
}
function Pending(p: { row: Entry }) {
  return (
    <Panel>
      <Label bold>{p.row.note || p.row.filename}</Label>
      <Label muted size={13}>
        {p.row.server_id ? "等待同步" : "仅在手机"} · 第 {p.row.meta_version} 版
      </Label>
      <If when={p.row.error}>
        <Label error>{p.row.error}</Label>
      </If>
      <Row>
        <If when={p.row.server_id === activeId()}>
          <Button label="改备注" action={() => edit(p.row)} />
        </If>
        <If when={!p.row.server_id && activeId()}>
          <Button label="发送给当前电脑" action={() => assign(p.row)} />
        </If>
      </Row>
    </Panel>
  );
}
const knobs = [
  ["exposure_ev", "曝光", " EV"],
  ["contrast", "反差", ""],
  ["highlights", "高光", ""],
  ["shadows", "阴影", ""],
  ["saturation", "饱和度", ""],
  ["temperature_k", "色温", " K"],
  ["vibrance", "自然饱和度", ""],
] as const;
function Formula(p: { r: Recipe }) {
  return (
    <View class="gap-2 py-2">
      <Label bold>调色参数方案</Label>
      <If when={p.r.mood || p.r.summary}>
        <Label muted>{p.r.mood || p.r.summary}</Label>
      </If>
      <Each of={knobs}>
        {(k) => (
          <If when={Number.isFinite(p.r[k()[0]])}>
            <View class="flex-row justify-between">
              <Label muted>{k()[1]}</Label>
              <Label bold>
                {Number(p.r[k()[0]]!.toFixed(2))}
                {k()[2]}
              </Label>
            </View>
          </If>
        )}
      </Each>
    </View>
  );
}
function Card(p: { item: Inspiration }) {
  return (
    <View class="pb-4">
      <Panel>
        <Thumb path={thumb("inspirations", p.item.id)} height={216} contain />
        <View class="flex-row rounded-lg overflow-hidden">
          <Each of={p.item.palette_hex}>
            {(color) => <View class="flex-1 h-5" style={{ backgroundColor: color() }} />}
          </Each>
        </View>
        <Label bold size={17}>
          {p.item.note || p.item.filename}
        </Label>
        <Label muted size={13}>
          {p.item.sentiment === "dislike"
            ? "避雷"
            : p.item.sentiment === "reference_only"
              ? "参考"
              : "喜欢"}
          {p.item.tags.length ? " · " + p.item.tags.join("  ") : ""}
        </Label>
        <If when={p.item.style_card?.summary}>
          <Label>{p.item.style_card?.summary}</Label>
        </If>
        <If when={analysis(p.item)}>
          <Label accent>{analysis(p.item)}</Label>
        </If>
        <If
          when={recipe(p.item)}
          else={<Label muted>{analysis(p.item) ? "分析完成后会显示调色参数" : "电脑还没提取出调色参数"}</Label>}
        >
          {(r) => <Formula r={r()} />}
        </If>
        <Row>
          <Button label="改备注" action={() => edit(p.item)} />
          <If when={recipe(p.item)}>
            <Button
              grow
              active
              disabled={sending()}
              label="在电脑上套用这套调色"
              action={() => command({ command: "apply_inspiration", targetId: p.item.id, prompt: "" })}
            />
          </If>
        </Row>
      </Panel>
    </View>
  );
}
function Header() {
  return (
    <View class="gap-4 pb-4">
      <Editor />
      <If when={!session()}>
        <Button label={activeId() ? "解锁电脑同步" : "配对电脑"} action={() => goto(2)} />
      </If>
      <Each of={pending()}>{(r) => <Pending row={r()} />}</Each>
      <If when={activeId()}>
        <Each of={latest(queue(), "")}>{(r) => <Pending row={r()} />}</Each>
      </If>
      <If when={library().length}>
        <Label size={19} bold>
          电脑灵感库 · {library().length}
        </Label>
      </If>
    </View>
  );
}
export function Inspirations() {
  return (
    <If
      when={editing()}
      else={
        <List
          each={library()}
          keyExtractor={(i) => i.id}
          header={() => <Header />}
          estimatedItemSize={540}
          style={{ flex: 1, backgroundColor: c().bg }}
          contentClass="px-4 pb-6"
        >
          {(item) => <Card item={item()} />}
        </List>
      }
    >
      <Scroll class="flex-1">
        <View class="px-4 pb-6">
          <Editor />
        </View>
      </Scroll>
    </If>
  );
}
