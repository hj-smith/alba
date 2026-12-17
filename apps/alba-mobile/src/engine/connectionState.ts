import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { AppState } from 'react-native';
import type { AppSettings, DesktopConnection } from '../types';
import { getRemoteDeviceToken } from '../storage/secrets';
import {
  INITIAL_FAILURE_WINDOW,
  PROBE_TIMEOUT_MS,
  resolveDesktopProbeState,
  type FailureWindow,
  type ProbeOutcome,
} from './connectionMachine';
import { buildAlbaHeaders, parseHttpError } from './syncProtocol';
import { joinApi, normalizeServerUrl, transportError } from './url';

export {
  CONNECTED_POLL_MS,
  CONNECTION_LABELS,
  OFFLINE_GRACE_MS,
  OFFLINE_MIN_FAILURES,
  PROBE_TIMEOUT_MS,
  RETRY_POLL_MS,
  resolveDesktopProbeState,
} from './connectionMachine';

export type ConnectionStatus = {
  state: DesktopConnection;
  reason?: string;
  serverName?: string;
};

export const DesktopConnectionContext = createContext<ConnectionStatus & { retry: () => void }>({
  state: 'local',
  retry: () => {},
});

export function useDesktopStatus() {
  return useContext(DesktopConnectionContext);
}

export function useDesktopConnection(settings: AppSettings | null, onReconnect: () => void) {
  const normalizedUrl = settings ? normalizeServerUrl(settings.serverUrl) : '';
  const targetKey = settings && normalizedUrl ? JSON.stringify([normalizedUrl, settings.deviceId]) : '';
  const [status, setStatus] = useState<ConnectionStatus & { targetKey: string }>();
  const previous = useRef(status);
  const triggerProbeRef = useRef<(() => void) | null>(null);

  const retry = useCallback(() => {
    triggerProbeRef.current?.();
  }, []);

  useEffect(() => {
    if (!targetKey || !settings) {
      triggerProbeRef.current = null;
      return;
    }
    const serverUrl = normalizedUrl;
    let active = true;
    let request: AbortController | undefined;
    let nextTimer: ReturnType<typeof setTimeout> | undefined;
    let tracker: FailureWindow = { ...INITIAL_FAILURE_WINDOW };

    async function probe() {
      if (!active || request || AppState.currentState === 'background' || AppState.currentState === 'inactive') {
        return;
      }
      if (nextTimer) clearTimeout(nextTimer);
      const controller = new AbortController();
      request = controller;
      const probeStartedAt = Date.now();
      const timeout = setTimeout(() => controller.abort(), PROBE_TIMEOUT_MS);

      let outcome: ProbeOutcome = 'failed';
      let reason: string | undefined;
      let serverName = settings?.serverName;

      try {
        const blocked = transportError(serverUrl);
        if (blocked) throw new Error(blocked);
        const deviceToken = await getRemoteDeviceToken();
        const apiPath = deviceToken ? '/api/device-pair/ping' : '/api/health';
        const response = await fetch(joinApi(serverUrl, apiPath), {
          method: 'GET',
          headers: buildAlbaHeaders({ serverUrl, deviceToken }),
          signal: controller.signal,
        });

        if (!response.ok) {
          if (response.status === 401 || response.status === 403) {
            outcome = 'unpaired';
          }
          reason = (await parseHttpError(response)).message;
        } else {
          const body = (await response.json().catch(() => null)) as Record<string, unknown> | null;
          if (body && body.ok === true) {
            outcome = 'connected';
            if (typeof body.serverName === 'string' && body.serverName.trim()) {
              serverName = body.serverName.trim();
            }
          } else {
            reason = '电脑上的 Alba 没有正常回应，请稍后再试';
          }
        }
      } catch (err) {
        reason = controller.signal.aborted
          ? '电脑 8 秒没有回应；照片会先存在待同步列表里，连上后自动发送'
          : err instanceof Error
            ? err.message
            : String(err);
      } finally {
        clearTimeout(timeout);
      }

      if (!active || request !== controller) return;
      request = undefined;

      const last = previous.current;
      const currentState: DesktopConnection = last?.targetKey === targetKey ? last.state : 'checking';
      const decision = resolveDesktopProbeState(currentState, tracker, outcome, probeStartedAt, Date.now());
      tracker = decision.tracker;

      if (
        last?.state !== decision.state ||
        last.targetKey !== targetKey ||
        last.reason !== reason ||
        last.serverName !== serverName
      ) {
        const updated = { targetKey, state: decision.state, reason, serverName };
        previous.current = updated;
        setStatus(updated);
      }

      if (decision.recovered) {
        onReconnect();
      }
      nextTimer = setTimeout(probe, decision.nextDelayMs);
    }

    triggerProbeRef.current = () => {
      if (nextTimer) clearTimeout(nextTimer);
      void probe();
    };

    void probe();

    const subscription = AppState.addEventListener('change', (nextAppState) => {
      if (nextAppState === 'active') {
        void probe();
      } else {
        if (nextTimer) clearTimeout(nextTimer);
        request?.abort();
        request = undefined;
      }
    });

    return () => {
      active = false;
      triggerProbeRef.current = null;
      if (nextTimer) clearTimeout(nextTimer);
      request?.abort();
      subscription.remove();
    };
  }, [normalizedUrl, onReconnect, settings, targetKey]);

  return {
    state: targetKey ? (status?.targetKey === targetKey ? status.state : 'checking') : ('local' as DesktopConnection),
    reason: status?.targetKey === targetKey ? status.reason : undefined,
    serverName: status?.targetKey === targetKey ? status.serverName : settings?.serverName,
    retry,
  };
}
