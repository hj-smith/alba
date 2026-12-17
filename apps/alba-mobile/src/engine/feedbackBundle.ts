import type { AppSettings, DesktopConnection } from '../types';

export const ALBA_ISSUES_URL = 'https://github.com/hj-smith/alba/issues/new';

/**
 * Strips private LAN IPs, Tailscale CGNAT IPs, credentials, and hostnames before sharing feedback.
 */
export function sanitizeDiagnosticText(raw: string): string {
  return raw
    .replace(/Bearer\s+[A-Za-z0-9._~+/=-]+/gi, 'Bearer [REDACTED]')
    .replace(/(sk|api|token)[_-][A-Za-z0-9._-]{8,}/gi, '[REDACTED_SECRET]')
    .replace(/\b(?:10|127)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b/g, '[PRIVATE_IP]')
    .replace(/\b192\.168\.\d{1,3}\.\d{1,3}\b/g, '[PRIVATE_IP]')
    .replace(/\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b/g, '[PRIVATE_IP]')
    .replace(/\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b/g, '[TAILSCALE_IP]');
}

export function buildSanitizedFeedbackBundle(input: {
  appVersion: string;
  platform: string;
  connectionState: DesktopConnection;
  connectionReason?: string;
  pendingOutboxCount: number;
  settings: AppSettings;
}): string {
  const hasServer = Boolean(input.settings.serverUrl.trim());
  let serverScheme = 'none';
  let hasSubpath = false;
  if (hasServer) {
    try {
      const u = new URL(input.settings.serverUrl.includes('://') ? input.settings.serverUrl : `http://${input.settings.serverUrl}`);
      serverScheme = u.protocol.replace(':', '');
      hasSubpath = u.pathname !== '/' && u.pathname !== '';
    } catch {
      serverScheme = 'invalid';
    }
  }

  const lines = [
    '### Alba 手机版故障诊断信息（不含隐私与原片）',
    `- 客户端版本：\`alba-mobile ${input.appVersion}\``,
    `- 运行平台：\`${input.platform}\``,
    `- 连接状态：\`${input.connectionState}\``,
    `- 连接方式：\`scheme=${serverScheme}, subpath=${hasSubpath}, paired=${Boolean(input.settings.deviceId)}\``,
    `- 待同步列表待发张数：\`${input.pendingOutboxCount}\``,
    `- 外观模式：\`${input.settings.themeMode}\` · 默认场景：\`${input.settings.defaultSceneBucket}\``,
    `- 自动分析风格：\`${input.settings.autoAnalyzeWithLlm ? '开启' : '关闭'}\``,
    ...(input.connectionReason ? [`- 最近连接说明：\`${sanitizeDiagnosticText(input.connectionReason)}\``] : []),
    '',
    '### 问题描述',
    '（请补充复现步骤或期望表现）',
  ];
  return lines.join('\n');
}

export function buildGitHubIssueUrl(title: string, body: string): string {
  const params = new URLSearchParams({
    title,
    body,
    labels: 'mobile',
  });
  return `${ALBA_ISSUES_URL}?${params.toString()}`;
}
