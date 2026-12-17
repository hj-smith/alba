import { effect, Image, signal, Text, View, type JSX, type Signal } from "nsh";
import { Input } from "nsh/base";
import { api } from "./protocol";
import { day, run, session } from "./state";

const dark = {
  bg: "#18181A",
  panel: "#232325",
  field: "#303033",
  fg: "#F4F4F5",
  quiet: "#B4B4B8",
  accent: "#E5A93B",
  error: "#FF9787",
};
const light = {
  bg: "#D6D6D7",
  panel: "#ECECED",
  field: "#FFFFFF",
  fg: "#1C1C1E",
  quiet: "#56565B",
  accent: "#865000",
  error: "#A32C19",
};
export const c = () => (day() ? light : dark);
export function Label(p: {
  children: JSX.Element;
  size?: number;
  muted?: boolean;
  accent?: boolean;
  error?: boolean;
  bold?: boolean;
}) {
  return (
    <Text
      style={{
        fontSize: p.size ?? 15,
        fontWeight: p.bold ? 600 : 400,
        color: p.error ? c().error : p.accent ? c().accent : p.muted ? c().quiet : c().fg,
      }}
    >
      {p.children}
    </Text>
  );
}
export function Panel(p: { children: JSX.Element }) {
  return (
    <View class="p-4 gap-3 rounded-2xl" style={{ backgroundColor: c().panel }}>
      {p.children}
    </View>
  );
}
export function Row(p: { children: JSX.Element }) {
  return <View class="flex-row flex-wrap items-center gap-2">{p.children}</View>;
}
export function Button(p: {
  label: string;
  action: () => void | Promise<void>;
  active?: boolean;
  disabled?: boolean;
  id?: string;
  grow?: boolean;
}) {
  return (
    <View
      testID={p.id}
      role="button"
      accessibilityLabel={p.label}
      disabled={p.disabled}
      onPress={() => void run(async () => p.action())}
      activeStyle={{ opacity: 0.62 }}
      class="rounded-xl items-center justify-center px-3"
      style={{
        minHeight: 44,
        flexGrow: p.grow ? 1 : 0,
        backgroundColor: p.active ? "#E5A93B" : c().field,
        opacity: p.disabled ? 0.5 : 1,
      }}
    >
      <Text
        style={{ color: p.active ? "#191817" : c().fg, fontSize: 14, fontWeight: p.active ? 650 : 500 }}
      >
        {p.label}
      </Text>
    </View>
  );
}
export function Field(p: {
  value: Signal<string>;
  hint: string;
  id: string;
  mask?: boolean;
  digits?: boolean;
  url?: boolean;
  multi?: boolean;
}) {
  return (
    <Input
      testID={p.id}
      placeholder={p.hint}
      value={p.value()}
      onChange={({ value }) => p.value.set(value)}
      multiline={p.multi}
      keyboardType={p.digits ? "number-pad" : p.url ? "url" : "default"}
      masked={p.mask}
      maxLength={p.digits ? 6 : undefined}
      autoCapitalize="none"
      autoCorrect={false}
      style={{
        height: p.multi ? 78 : 48,
        paddingHorizontal: 12,
        paddingVertical: 10,
        borderRadius: 11,
        color: c().fg,
        backgroundColor: c().field,
        placeholderColor: c().quiet,
        fontSize: 15,
      }}
    />
  );
}

export function Thumb(p: { path: string; height: number; contain?: boolean }) {
  const src = signal(""),
    error = signal(""),
    reload = signal(0);
  effect(() => {
    const s = session(),
      path = p.path;
    reload();
    let current = true,
      blob = "";
    src.set("");
    error.set("");
    if (s)
      api.thumb(s, path).then(
        (data) => {
          if (current) {
            blob = data;
            src.set(data);
          } else URL.revokeObjectURL(data);
        },
        (e) => {
          if (current) error.set(String(e));
        },
      );
    return () => {
      current = false;
      if (blob) URL.revokeObjectURL(blob);
    };
  });
  return (
    <View
      class="items-center justify-center overflow-hidden rounded-xl"
      style={{ height: p.height, backgroundColor: c().bg }}
    >
      <If
        when={src()}
        else={
          <If when={error()} else={<Label muted>正在读取照片…</Label>}>
            <Label error size={12}>
              {error()}
            </Label>
            <Button label="重试预览" action={() => reload.update((n) => n + 1)} />
          </If>
        }
      >
        <Image
          src={src()}
          style={{ width: "100%", height: "100%", objectFit: p.contain ? "contain" : "cover" }}
          onError={({ message }) => {
            src.set("");
            error.set(message);
          }}
        />
      </If>
    </View>
  );
}
