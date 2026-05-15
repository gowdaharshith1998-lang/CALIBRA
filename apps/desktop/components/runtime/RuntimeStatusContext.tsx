"use client";

import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { getHealth, getReadiness } from "@/lib/api";

export type RuntimeState = "healthy" | "degraded" | "offline";

export interface RuntimeStatusValue {
  state: RuntimeState;
  services: Record<string, string>;
  lastSuccessAt: number | null;
  disconnected: boolean;
}

const DEFAULT_VALUE: RuntimeStatusValue = {
  state: "offline",
  services: {},
  lastSuccessAt: null,
  disconnected: true,
};

const RuntimeContext = createContext<RuntimeStatusValue>(DEFAULT_VALUE);

export function useRuntimeStatus(): RuntimeStatusValue {
  return useContext(RuntimeContext);
}

const STALE_MS = 5000;

function isServiceOk(value: string): boolean {
  const s = String(value || "").toLowerCase();
  return s === "ok" || s === "running" || s === "ready" || s === "healthy";
}

export function RuntimeStatusProvider({
  children,
  intervalMs = 2000,
}: {
  children: ReactNode;
  intervalMs?: number;
}): JSX.Element {
  const [value, setValue] = useState<RuntimeStatusValue>(DEFAULT_VALUE);

  useEffect(() => {
    let cancelled = false;

    async function tick() {
      try {
        const [health, readiness] = await Promise.all([getHealth(), getReadiness()]);
        if (cancelled) return;
        const services = {
          ...(health?.services || {}),
          ...(readiness?.services || {}),
        };
        const baseStatus = String(readiness?.status || health?.status || "").toLowerCase();
        const baseOk = baseStatus === "ok" || baseStatus === "ready" || baseStatus === "running";
        const allServicesOk = Object.values(services).every(isServiceOk);
        const state: RuntimeState = baseOk && allServicesOk ? "healthy" : "degraded";
        setValue({
          state,
          services,
          lastSuccessAt: Date.now(),
          disconnected: false,
        });
      } catch {
        if (cancelled) return;
        setValue((current) => {
          const now = Date.now();
          const noBaseline = current.lastSuccessAt === null;
          const stale =
            current.lastSuccessAt !== null && now - current.lastSuccessAt > STALE_MS;
          if (noBaseline || stale) {
            return {
              state: "offline",
              services: current.services,
              lastSuccessAt: current.lastSuccessAt,
              disconnected: true,
            };
          }
          return current;
        });
      }
    }

    void tick();
    const id = setInterval(() => void tick(), intervalMs);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [intervalMs]);

  return <RuntimeContext.Provider value={value}>{children}</RuntimeContext.Provider>;
}
