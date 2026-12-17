import { mount, setTheme, View } from "nsh";
import { BackHandler, Icon, isAvailable, TabBar } from "nsh/mobile";
import { Inspirations } from "./src/Inspiration";
import { Review, Studio } from "./src/Studio";
import { Settings } from "./src/Settings";
import { Button, c, Label, Row } from "./src/ui";
import {
  failure,
  goto,
  networkError,
  notice,
  online,
  pending,
  saved,
  section,
  selected,
  session,
  start,
  sync,
} from "./src/state";

const titles = ["灵感", "审片", "设备"];
const shapes = [
  "M3 4H21V20H3Z M3 16L9 10L15 16L18 13L21 16 M16 8h1",
  "M2 12Q12 -3 22 12Q12 27 2 12Z M9 12a3 3 0 1 1 6 0a3 3 0 1 1 -6 0",
  "M3 4H21V16H3Z M12 16V20 M8 20H16",
];
function icon(i: number) {
  return (
    '<svg viewBox="0 0 24 24" width="24" height="24" xmlns="http://www.w3.org/2000/svg"><path d="' +
    shapes[i] +
    '" fill="none" stroke="black" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>'
  );
}
function Navigation() {
  return (
    <If
      when={isAvailable}
      else={
        <View class="p-3">
          <Row>
            <Each of={titles}>
              {(title, i) => (
                <Button grow label={title()} active={section() === i()} action={() => goto(i())} />
              )}
            </Each>
          </Row>
        </View>
      }
    >
      <TabBar
        items={[
          {
            title: "灵感",
            icon: <Icon svg={icon(0)} />,
            badge: pending().length ? String(pending().length) : null,
          },
          { title: "审片", icon: <Icon svg={icon(1)} /> },
          { title: "设备", icon: <Icon svg={icon(2)} /> },
        ]}
        selectedIndex={section()}
        onChange={({ index }) => goto(index)}
        style={{ backgroundColor: c().bg }}
      />
    </If>
  );
}
function App() {
  setTheme({ cssVars: { light: { primary: "#865000" }, dark: { primary: "#E5A93B" } } });
  start();
  BackHandler.on("press", () => {
    if (selected()) {
      selected.set("");
      return true;
    }
    return false;
  });
  return (
    <View
      class="flex-1 pt-[env(safe-area-inset-top)] pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]"
      style={{ backgroundColor: c().bg }}
    >
      <If when={!selected()}>
        <View class="flex-row justify-between items-center px-4 py-4">
          <View class="gap-1">
            <Label accent size={13} bold>
              ALBA 晨曦
            </Label>
            <Label size={28} bold>
              {["灵感库", "沙发审片", "设备与设置"][section()]}
            </Label>
          </View>
          <Button
            id="connect"
            label={
              session() ? (online() ? "在线 · 刷新" : "重新连接") : saved() ? "解锁同步" : "未配对"
            }
            action={() => (session() ? sync(true) : goto(2))}
          />
        </View>
      </If>
      <If when={failure() || networkError() || notice()}>
        <View
          class="px-4 pb-3"
          onPress={() => {
            failure.set("");
            notice.set("");
          }}
        >
          <Label error={!!(failure() || networkError())} accent size={14}>
            {failure() || networkError() || notice()}
          </Label>
        </View>
      </If>
      <If
        when={selected()}
        else={
          <View class="flex-1">
            <If when={section() === 0}>
              <Inspirations />
            </If>
            <If when={section() === 1}>
              <Studio />
            </If>
            <If when={section() === 2}>
              <Settings />
            </If>
            <Navigation />
          </View>
        }
      >
        <Review />
      </If>
    </View>
  );
}
mount(App);
