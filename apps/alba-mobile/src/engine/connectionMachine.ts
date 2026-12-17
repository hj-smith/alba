import type { DesktopConnection } from '../types';

export const PROBE_TIMEOUT_MS = 8000;
export const CONNECTED_POLL_MS = 10000;
export const RETRY_POLL_MS = 2500;
export const OFFLINE_GRACE_MS = 18000;
export const OFFLINE_MIN_FAILURES = 3;

export type ProbeOutcome = 'connected' | 'unpaired' | 'failed';

export type FailureWindow = {
  firstFailureAt: number | null;
  consecutiveFailures: number;
};

export type ConnectionTransition = {
  state: DesktopConnection;
  tracker: FailureWindow;
  nextDelayMs: number;
  recovered: boolean;
};

export const INITIAL_FAILURE_WINDOW: FailureWindow = {
  firstFailureAt: null,
  consecutiveFailures: 0,
};

/**
 * Praxis-proven 18s / 3-consecutive-failure debounced connection state machine.
 * Prevents flaky cellular/Wi-Fi transitions or Tailscale DERP handoffs from flashing offline.
 */
export function resolveDesktopProbeState(
  currentState: DesktopConnection,
  tracker: FailureWindow,
  outcome: ProbeOutcome,
  probeStartedAt: number,
  now: number,
): ConnectionTransition {
  if (outcome === 'connected') {
    return {
      state: 'connected',
      tracker: { firstFailureAt: null, consecutiveFailures: 0 },
      nextDelayMs: CONNECTED_POLL_MS,
      recovered: tracker.consecutiveFailures > 0 || currentState === 'offline' || currentState === 'unpaired',
    };
  }
  if (outcome === 'unpaired') {
    return {
      state: 'unpaired',
      tracker: { firstFailureAt: null, consecutiveFailures: 0 },
      nextDelayMs: CONNECTED_POLL_MS,
      recovered: false,
    };
  }

  const firstFailureAt = tracker.firstFailureAt ?? probeStartedAt;
  const consecutiveFailures = tracker.consecutiveFailures + 1;
  const elapsed = Math.max(0, now - firstFailureAt);
  const nextTracker: FailureWindow = { firstFailureAt, consecutiveFailures };

  if (currentState === 'offline') {
    return { state: 'offline', tracker: nextTracker, nextDelayMs: RETRY_POLL_MS, recovered: false };
  }
  if (consecutiveFailures >= OFFLINE_MIN_FAILURES && elapsed >= OFFLINE_GRACE_MS) {
    return { state: 'offline', tracker: nextTracker, nextDelayMs: RETRY_POLL_MS, recovered: false };
  }
  return { state: currentState, tracker: nextTracker, nextDelayMs: RETRY_POLL_MS, recovered: false };
}

export const CONNECTION_LABELS: Record<DesktopConnection, string> = {
  local: '仅手机离线模式',
  checking: '正在连接电脑',
  connected: '电脑已连接',
  offline: '电脑暂时离线（照片先存手机）',
  unpaired: '需要重新配对',
};
