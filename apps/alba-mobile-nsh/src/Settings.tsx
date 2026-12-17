import { Scroll, View } from "nsh";
import {
  recoverable,
  assign,
  address,
  busy,
  check,
  code,
  day,
  online,
  pair,
  password,
  saved,
  session,
  toggle,
  unpair,
} from "./state";
import { Button, Field, Label, Panel, Row } from "./ui";

export function Settings() {
  return (
    <Scroll class="flex-1">
      <View class="px-4 pb-6 gap-4">
        <Panel>
          <Label bold size={19}>
            {saved()?.serverName ?? "连接电脑"}
          </Label>
          <If
            when={saved()}
            else={
              <View class="gap-3">
                <Label muted>
                  在电脑端打开“连接手机”，把那里显示的电脑地址和 6 位配对码填到下面。
                </Label>
                <Field id="address" value={address} hint="电脑地址，如 192.168.1.8:8787" url />
                <Label muted size={13}>
                  照抄电脑上显示的地址即可。同一局域网内可直接连接；通过公网连接时会自动使用加密连接（HTTPS）。
                </Label>
                <Field id="code" value={code} hint="6 位配对码" digits />
              </View>
            }
          >
            <Label muted>{saved()?.base}</Label>
            <Label>
              {session() ? (online() ? "已配对 · 在线" : "已配对 · 等待连接") : "已配对 · 等待解锁"}
            </Label>
          </If>
          <If when={!session()}>
            <Field
              id="pass"
              value={password}
              mask
              hint={saved() ? "输入解锁密码" : "设置本机解锁密码，至少 8 位"}
            />
            <Label muted size={13}>
              这个密码只用来在本机加密保存连接凭证，每次重新打开应用时输入。忘记了也没关系，解除配对后重新连接即可。
            </Label>
          </If>
          <Row>
            <If when={!session()}>
              <Button grow active label={saved() ? "解锁" : "配对"} disabled={busy()} action={pair} />
            </If>
            <Button grow label="测试连接" action={check} />
            <If when={saved()}>
              <Button grow label="解除配对" disabled={busy()} action={unpair} />
            </If>
          </Row>
          <Label muted size={13}>
            为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接，但同一网络里的其他设备有可能看到传输的照片和备注，请只在家里、工作室等可信网络中使用。解除配对后，如想让这台手机彻底无法再访问电脑，请在电脑端“连接手机”里移除它。
          </Label>
        </Panel>
        <Panel>
          <Label bold>手机上的数据保护</Label>
          <Label muted size={13}>
            连接凭证用你的解锁密码在本机高强度加密保存，并且只对这台电脑有效；解锁密码本身不会被保存。待发送的照片、备注和标签放在应用自己的私有空间里，其他应用读不到；照片送达电脑、不再需要后会自动从手机上删除。
          </Label>
        </Panel>
        <If when={recoverable().length}>
          <Panel>
            <Label bold>上次配对留下的灵感</Label>
            <Label muted>这台电脑的名称和地址没变，但已经重新配对过。确认是同一台电脑后，可以逐张继续发送。</Label>
            <Each of={recoverable()}>
              {(r) => (
                <Button label={"恢复同步 · " + (r().note || r().filename)} action={() => assign(r())} />
              )}
            </Each>
          </Panel>
        </If>
        <Panel>
          <Label bold>审片环境</Label>
          <Button label={day() ? "切换至夜间暗房" : "切换至日间中性灰"} action={toggle} />
          <Label muted>
            没网时灵感会先存在手机上，解锁并打开应用后自动发送。打星、留用和淘汰会直接保存到电脑；修图由电脑完成，手机只看预览。
          </Label>
        </Panel>
        <Panel>
          <Label bold>从其他应用收图</Label>
          <Label>Android · 在相册选择一张或多张照片，点“分享”，选择 Alba。</Label>
          <Label>iPhone · 在分享菜单选择“存入 Alba”，再打开 Alba 整理备注。也可从相册直接选图。</Label>
          <Label muted>
            小红书、Instagram 如果只分享网址，请先把有权使用的图片存到相册，再分享图片。
          </Label>
        </Panel>
      </View>
    </Scroll>
  );
}
