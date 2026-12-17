import { List, Scroll, signal, View, Text } from "nsh";
import { personas, status, thumb, type Photo } from "./protocol";
import {
  command,
  goto,
  run,
  jobs,
  photo,
  photos,
  review,
  reviewing,
  selected,
  sending,
  session,
} from "./state";
import { Button, Field, Label, Panel, Row, Thumb, c } from "./ui";

const diversity = [
  [0.2, "统一 20%"],
  [0.55, "均衡 55%"],
  [0.85, "多变 85%"],
] as const;
const kinds = { apply_inspiration: "套用灵感", redevelop: "单张高清重算", hetero_batch: "智能批量精修" };
const shortcuts = ["压高光提暗部", "通透电影暖金", "低饱和银盐黑白", "锐化通透风光"];
const marks = (p: Photo) =>
  "★".repeat(p.rating) +
  "☆".repeat(5 - p.rating) +
  (p.flag === 1 ? "  留用" : p.flag === -1 ? "  淘汰" : "");

function Batch() {
  const style = signal<keyof typeof personas>("commercial"),
    spread = signal<0.2 | 0.55 | 0.85>(0.55);
  return (
    <Panel>
      <Label bold size={18}>
        智能批量精修（按片定制风格）
      </Label>
      <Label muted>先在电脑上选好要修的那批照片，再在这里选风格，以及每张之间的变化程度。</Label>
      <Row>
        <Each of={Object.keys(personas) as (keyof typeof personas)[]}>
          {(key) => (
            <Button
              grow
              label={personas[key()]}
              active={style() === key()}
              action={() => style.set(key())}
            />
          )}
        </Each>
      </Row>
      <Row>
        <Each of={diversity}>
          {(level) => (
            <Button
              grow
              label={level()[1]}
              active={spread() === level()[0]}
              action={() => spread.set(level()[0])}
            />
          )}
        </Each>
      </Row>
      <Button
        active
        disabled={sending()}
        label="开始批量精修"
        action={() => command({ command: "hetero_batch", persona: style(), diversity: spread() })}
      />
    </Panel>
  );
}
function StudioHeader() {
  const mode = signal(0);
  return (
    <View class="gap-4 pb-4">
      <If when={session()} else={<Button label="连接电脑查看最近出片" action={() => goto(2)} />}>
        <Row>
          <Button grow label="最近出片" active={mode() === 0} action={() => mode.set(0)} />
          <Button grow id="batch" label="批量修图" active={mode() === 1} action={() => mode.set(1)} />
        </Row>
        <If when={mode() === 1}>
          <Batch />
        </If>
        <If when={jobs().length}>
          <Panel>
            <Label bold>修图任务 · {jobs().length}</Label>
            <Each of={jobs().slice(0, 3)}>
              {(job) => (
                <Label size={14} error={job().status === "failed" || job().status === "partial_failed"}>
                  {kinds[job().command]} · {status(job())}
                </Label>
              )}
            </Each>
            <If when={jobs().length > 3}>
              <Button
                label={mode() === 2 ? "收起任务" : "查看全部任务"}
                action={() => mode.set(mode() === 2 ? 0 : 2)}
              />
            </If>
            <If when={mode() === 2}>
              <Each of={jobs().slice(3)}>
                {(job) => (
                  <Label size={14} error={job().status === "failed" || job().status === "partial_failed"}>
                    {kinds[job().command]} · {status(job())}
                  </Label>
                )}
              </Each>
            </If>
          </Panel>
        </If>
        <Label bold size={18}>
          最近出片 · {photos().length}
        </Label>
        <If when={!photos().length}>
          <Label muted>电脑导出照片后，就可以在这里打星、留用或淘汰。</Label>
        </If>
      </If>
    </View>
  );
}
export function Studio() {
  return (
    <List
      class="flex-1"
      each={photos()}
      keyExtractor={(p) => p.id}
      estimatedItemSize={282}
      header={() => <StudioHeader />}
      contentClass="px-4 pb-6"
    >
      {(item) => (
        <View
          role="button"
          testID={"photo-" + item().id}
          onPress={() => selected.set(item().id)}
          class="pb-6 gap-2"
        >
          <Thumb path={thumb("gallery", item().id)} height={212} />
          <Label bold>{item().filename}</Label>
          <Label accent size={14}>
            {marks(item())} {item().recipe_label ?? ""}
          </Label>
        </View>
      )}
    </List>
  );
}
export function Review() {
  const prompt = signal(""),
    full = signal(false);
  return (
    <If when={photo()}>
      {(item) => (
        <View class="flex-1 gap-3 px-4 pb-[env(safe-area-inset-bottom)]">
          <Row>
            <Button label="返回" action={() => (full() ? full.set(false) : selected.set(""))} />
            <View class="flex-1">
              <Label bold>{item().filename}</Label>
            </View>
            <If when={!full()}>
              <Button label="全屏" action={() => full.set(true)} />
            </If>
          </Row>
          <If
            when={full()}
            else={
              <Scroll class="flex-1">
                <View class="gap-4 pb-6">
                  <View onPress={() => full.set(true)}>
                    <Thumb path={thumb("gallery", item().id)} height={310} contain />
                  </View>
                  <Row>
                    <Each of={[1, 2, 3, 4, 5]}>
                      {(star) => (
                        <View
                          role="button"
                          class="flex-1 items-center justify-center h-12"
                          accessibilityLabel={star() + " 星"}
                          disabled={reviewing()}
                          onPress={() => void run(() => review({ rating: star() }))}
                        >
                          <Text
                            style={{
                              fontSize: 30,
                              color: star() <= item().rating ? c().accent : c().quiet,
                            }}
                          >
                            {star() <= item().rating ? "★" : "☆"}
                          </Text>
                        </View>
                      )}
                    </Each>
                  </Row>
                  <Row>
                    <Button
                      grow
                      label="留用"
                      disabled={reviewing()}
                      active={item().flag === 1}
                      action={() => review({ flag: item().flag === 1 ? 0 : 1 })}
                    />
                    <Button
                      grow
                      label="淘汰"
                      disabled={reviewing()}
                      active={item().flag === -1}
                      action={() => review({ flag: item().flag === -1 ? 0 : -1 })}
                    />
                  </Row>
                  <Panel>
                    <Label bold size={18}>
                      发送到电脑高清重算
                    </Label>
                    <Field value={prompt} id="prompt" hint="希望电脑怎样调整这张照片？" multi />
                    <Row>
                      <Each of={shortcuts}>
                        {(s) => (
                          <Button
                            grow
                            label={s()}
                            active={prompt() === s()}
                            action={() => prompt.set(s())}
                          />
                        )}
                      </Each>
                    </Row>
                    <Button
                      active
                      label="重算这张照片"
                      disabled={sending() || !prompt().trim()}
                      action={() =>
                        command({ command: "redevelop", targetId: item().id, prompt: prompt().trim() })
                      }
                    />
                  </Panel>
                </View>
              </Scroll>
            }
          >
            <View
              class="flex-1 justify-center"
              onPress={() => full.set(false)}
              onLayout={({ bounds }) => heightPx.set(bounds.size.height)}
            >
              <Thumb path={thumb("gallery", item().id)} height={heightPx()} contain />
            </View>
          </If>
        </View>
      )}
    </If>
  );
}
const heightPx = signal(400);
