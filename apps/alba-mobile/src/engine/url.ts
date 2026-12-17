/**
 * 明文 HTTP 只用于这些局域网地址：本机回环、RFC 1918 私网、Tailscale CGNAT、IPv4/IPv6 链路本地、IPv6 ULA、
 * mDNS（.local）与只在局域网 DNS 里解析的名字（单段主机名如 darkroom、.lan、.home.arpa）。
 * 公网域名、公网 IPv4 与公网 IPv6 一律只走 HTTPS，没有开关能放宽。
 */
export function isPrivateHost(hostname: string): boolean {
  const h = hostname.replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
  if (!h) return false;
  if (h === 'localhost' || h.endsWith('.localhost') || /\.(local|lan|home\.arpa)$/.test(h)) return true;
  const v4 = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(h);
  if (v4) {
    const a = Number(v4[1]);
    const b = Number(v4[2]);
    return (
      a === 127 ||
      a === 10 ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127) ||
      (a === 169 && b === 254)
    );
  }
  // ::1 回环、fc00::/7 ULA、fe80::/10 链路本地；其余 IPv6（如 2001:db8::1）都是公网
  if (h.includes(':')) return h === '::1' || /^f[cd]/.test(h) || /^fe[89ab]/.test(h);
  // 单段主机名（如 darkroom）只在局域网 DNS 中解析
  return !h.includes('.');
}

export const HTTPS_ONLY_MESSAGE = '为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接。';

/** 明文 HTTP 指向非局域网主机时返回提示，否则返回空串。 */
export function transportError(serverUrl: string): string {
  const normalized = normalizeServerUrl(serverUrl);
  if (!normalized) return '';
  try {
    const url = new URL(normalized);
    return url.protocol === 'http:' && !isPrivateHost(url.hostname) ? HTTPS_ONLY_MESSAGE : '';
  } catch {
    return '';
  }
}

/**
 * Normalizes desktop Alba server URLs across LAN IP, Tailscale (100.x.y.z),
 * bare IPv6, localhost/mDNS, and NAS/OpenList reverse-proxy subpaths (e.g. https://domain/alba/).
 */
export function normalizeServerUrl(input: string): string {
  const trimmed = input.trim();
  if (!trimmed) return '';
  if (/^[a-z][a-z\d+.-]*:\/\//i.test(trimmed)) {
    return trimmed.replace(/\/+$/, '');
  }

  // 裸 IPv6（如 2001:db8::1、fd7a::1）先补方括号，再与其他主机一样按是否局域网选协议
  const authority = trimmed.split(/[/?#]/, 1)[0] ?? '';
  const bareIpv6 = !authority.startsWith('[') && (authority.match(/:/g)?.length ?? 0) > 1;
  const value = bareIpv6 ? `[${authority}]${trimmed.slice(authority.length)}` : trimmed;
  const host = bareIpv6 ? `[${authority}]` : authority;

  // 未写协议：仅本机与局域网补 http://，其余（含带端口的公网域名、公网 IPv4/IPv6）一律补 https://
  const hostname = host.startsWith('[') ? host.slice(1, host.indexOf(']')) : (host.split(':', 1)[0] ?? '');
  const scheme = isPrivateHost(hostname) ? 'http://' : 'https://';
  return `${scheme}${value}`.replace(/\/+$/, '');
}

export function baseAndOrigin(serverUrl: string): { base: string; origin: string; referer: string } {
  const base = normalizeServerUrl(serverUrl);
  if (!base) return { base: '', origin: '', referer: '' };
  let origin = base;
  try {
    origin = new URL(base).origin;
  } catch {
    // Keep base as origin when URL constructor rejects unusual host syntax
  }
  return { base, origin, referer: `${base}/` };
}

/**
 * Joins a server base URL (preserving reverse-proxy subpaths like `/alba`) with an API path.
 */
export function joinApi(serverUrl: string, apiPath: string): string {
  const { base } = baseAndOrigin(serverUrl);
  if (!base) return apiPath;
  const cleanPath = apiPath.startsWith('/') ? apiPath : `/${apiPath}`;
  return `${base}${cleanPath}`;
}

export function isTailscaleAddress(serverUrl: string): boolean {
  const normalized = normalizeServerUrl(serverUrl);
  if (!normalized) return false;
  try {
    const host = new URL(normalized).hostname.toLowerCase();
    if (host.endsWith('.ts.net')) return true;
    const parts = host.split('.').map(Number);
    return parts.length === 4 && parts[0] === 100 && parts[1]! >= 64 && parts[1]! <= 127;
  } catch {
    return false;
  }
}
