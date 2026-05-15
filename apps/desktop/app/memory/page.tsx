"use client";

import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Cosmograph } from "@cosmograph/react";
import { Pause, Play, Radio, RefreshCw } from "lucide-react";
import { AppShell } from "@/components/shell/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { EmptyState } from "@/components/ui/EmptyState";
import { Input } from "@/components/ui/Input";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { getMemoryDetail, rememberText } from "@/lib/api";
import type { LiveMemoryEdge, LiveMemoryNode, MemoryDetail, MemoryIngestResponse } from "@/lib/types";

type StreamStatus = "connecting" | "live" | "reconnecting" | "offline";

const STATE_COLOR: Record<string, string> = {
  KNOW: "#32e26b",
  UNCERTAIN: "#f4a62a",
  UNKNOWN: "#8a94a6",
};

// Stable references for Cosmograph props. The React wrapper calls setConfig on
// every render where the props object shallow-differs, and setConfig rebuilds
// its duckdb-backed `t_cosmograph_points` table each time — which throws
// "Table already exists" when called twice. Keeping these constants (and the
// nodes/edges arrays) referentially stable lets react.memo skip the re-render.
const POINT_SIZE_RANGE: [number, number] = [3, 18];
const LINK_WIDTH_RANGE: [number, number] = [0.6, 10];
const POINT_INCLUDE_COLUMNS = ["*"];
const LINK_INCLUDE_COLUMNS = ["*"];

function supportsGraphCanvas(): boolean {
  if (typeof document === "undefined") return false;
  const canvas = document.createElement("canvas");
  return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
}

function streamUrl(): string {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  return `${protocol}://${window.location.host}/ws/memory`;
}

function applyNodeDelta(current: LiveMemoryNode[], incoming: LiveMemoryNode[], removed: string[] = []): LiveMemoryNode[] {
  const byId = new Map(current.map((node) => [node.id, node]));
  for (const node of incoming) byId.set(node.id, node);
  for (const id of removed) byId.delete(id);
  return Array.from(byId.values());
}

function applyEdgeDelta(current: LiveMemoryEdge[], incoming: LiveMemoryEdge[], removed: string[] = []): LiveMemoryEdge[] {
  const byId = new Map(current.map((edge) => [edge.id, edge]));
  for (const edge of incoming) byId.set(edge.id, edge);
  for (const id of removed) byId.delete(id);
  return Array.from(byId.values());
}

// A delta only matters to Cosmograph if it changes topology. Pure attribute
// drifts (staleness/activation tick) would force a setConfig and a duckdb
// table rebuild, which floods the console with "Table already exists".
function hasNodeTopologyChange(
  current: LiveMemoryNode[],
  incoming: LiveMemoryNode[],
  removed: string[],
): boolean {
  if (removed.length > 0) return true;
  if (incoming.length === 0) return false;
  const currentIds = new Set(current.map((n) => n.id));
  for (const item of incoming) if (!currentIds.has(item.id)) return true;
  return false;
}

function hasEdgeTopologyChange(
  current: LiveMemoryEdge[],
  incoming: LiveMemoryEdge[],
  removed: string[],
): boolean {
  if (removed.length > 0) return true;
  if (incoming.length === 0) return false;
  const currentIds = new Set(current.map((e) => e.id));
  for (const item of incoming) if (!currentIds.has(item.id)) return true;
  return false;
}

function nodeColor(node: LiveMemoryNode): string {
  const base = STATE_COLOR[node.knowledge_state] ?? STATE_COLOR.UNKNOWN;
  const opacity = Math.max(0.18, Math.min(1, Math.exp(-Math.max(0, node.staleness ?? 0))));
  const alpha = Math.round(opacity * 255).toString(16).padStart(2, "0");
  return `${base}${alpha}`;
}

function nodeSize(node: LiveMemoryNode): number {
  return Math.max(3, Math.min(18, Math.log((node.activation ?? 0) + 1) * 9));
}

function edgeColor(edge: LiveMemoryEdge): string {
  const fast = Math.max(0, Math.abs(edge.weight_fast ?? edge.weight ?? 0));
  const slow = Math.max(0.0001, Math.abs(edge.weight_slow ?? edge.weight ?? 0));
  return fast / slow > 1.15 ? "#ff9b45" : "#49b8ff";
}

function edgeWidth(edge: LiveMemoryEdge): number {
  return Math.max(0.6, Math.min(10, Math.abs(edge.effective_weight ?? edge.weight ?? 0) * 5));
}

export default function MemoryPage(): JSX.Element {
  const [nodes, setNodes] = useState<LiveMemoryNode[]>([]);
  const [edges, setEdges] = useState<LiveMemoryEdge[]>([]);
  const [status, setStatus] = useState<StreamStatus>("connecting");
  const [gpuAvailable, setGpuAvailable] = useState(true);
  const [paused, setPaused] = useState(false);
  const [selected, setSelected] = useState<MemoryDetail | null>(null);
  const [note, setNote] = useState("");
  const [message, setMessage] = useState("");
  const [lastIngest, setLastIngest] = useState<MemoryIngestResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [lastTick, setLastTick] = useState(0);
  const retryRef = useRef(500);

  useEffect(() => {
    setGpuAvailable(supportsGraphCanvas());
  }, []);

  useEffect(() => {
    let cancelled = false;
    let socket: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (cancelled) return;
      setStatus(retryRef.current > 500 ? "reconnecting" : "connecting");
      socket = new WebSocket(streamUrl());

      socket.onopen = () => {
        retryRef.current = 500;
        setStatus("live");
      };
      socket.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        if (payload.type === "snapshot") {
          setNodes(payload.data.nodes ?? []);
          setEdges(payload.data.edges ?? []);
          setLastTick(0);
          return;
        }
        if (payload.type === "delta") {
          const delta = payload.data ?? {};
          const incomingNodes: LiveMemoryNode[] = delta.nodes ?? [];
          const removedNodeIds: string[] = delta.removed_node_ids ?? [];
          const incomingEdges: LiveMemoryEdge[] = delta.edges ?? [];
          const removedEdgeIds: string[] = delta.removed_edge_ids ?? [];
          setLastTick(Number(delta.tick ?? 0));
          setNodes((current) => {
            if (!hasNodeTopologyChange(current, incomingNodes, removedNodeIds)) return current;
            return applyNodeDelta(current, incomingNodes, removedNodeIds);
          });
          setEdges((current) => {
            if (!hasEdgeTopologyChange(current, incomingEdges, removedEdgeIds)) return current;
            return applyEdgeDelta(current, incomingEdges, removedEdgeIds);
          });
        }
      };
      socket.onclose = () => {
        if (cancelled) return;
        setStatus("offline");
        const delay = retryRef.current;
        retryRef.current = Math.min(delay * 2, 8000);
        reconnectTimer = setTimeout(connect, delay);
      };
      socket.onerror = () => socket?.close();
    };

    connect();
    return () => {
      cancelled = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      socket?.close();
    };
  }, []);

  const graphNodes = useMemo(() => nodes.map((node, idx) => ({
    ...node,
    index: idx,
    color: nodeColor(node),
    size: nodeSize(node),
    label: node.text,
  })), [nodes]);

  const nodeIndexById = useMemo(() => {
    const map = new Map<string, number>();
    graphNodes.forEach((n, idx) => map.set(n.id, idx));
    return map;
  }, [graphNodes]);

  const graphEdges = useMemo(() => edges.map((edge) => ({
    ...edge,
    source: edge.source_id,
    target: edge.target_id,
    sourceIndex: nodeIndexById.get(edge.source_id),
    targetIndex: nodeIndexById.get(edge.target_id),
    color: edgeColor(edge),
    width: edgeWidth(edge),
  })).filter((edge) => edge.sourceIndex !== undefined && edge.targetIndex !== undefined), [edges, nodeIndexById]);

  async function onRemember(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!note.trim()) return;
    setBusy(true);
    setMessage("");
    try {
      const response = await rememberText(note);
      setLastIngest(response);
      setMessage("Memory note linked to graph.");
      setNote("");
    } catch (error: unknown) {
      setMessage((error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  // Ref-tracked graphNodes so the click handler can stay referentially stable
  // for react.memo while still resolving against the freshest data.
  const graphNodesRef = useRef(graphNodes);
  useEffect(() => {
    graphNodesRef.current = graphNodes;
  }, [graphNodes]);

  const selectNode = useCallback(async (index: number | undefined) => {
    if (index === undefined) return;
    const node = graphNodesRef.current[index];
    if (!node) return;
    setSelected(node);
    const detail = await getMemoryDetail(node.id);
    setSelected(detail);
  }, []);

  const counts = nodes.reduce<Record<string, number>>((acc, node) => {
    acc[node.knowledge_state] = (acc[node.knowledge_state] ?? 0) + 1;
    return acc;
  }, {});
  const connectionTone = status === "live" ? "ok" : status === "offline" ? "bad" : "warn";
  const useFallback = !gpuAvailable || nodes.length === 0;

  return (
    <AppShell activePath="/memory" title="Memory">
      <SectionHeader
        title="Memory Graph"
        subtitle="Live graph memory driven by heartbeat deltas."
        actions={
          <>
            <Badge tone={connectionTone}><Radio size={13} /> {status}</Badge>
            <Button type="button" tone="neutral" onClick={() => setPaused((value) => !value)}>
              {paused ? <Play size={15} /> : <Pause size={15} />}
              {paused ? "Resume animation" : "Pause animation"}
            </Button>
          </>
        }
      />

      <div className="memory-layout">
        <section className="grid">
          {status !== "live" ? (
            <div className="stream-banner"><RefreshCw size={15} /> Memory stream reconnecting through /ws/memory.</div>
          ) : null}

          <div className="living-graph">
            {useFallback ? (
              <div className="memory-fallback">
                {nodes.length === 0 ? <EmptyState>No memories yet.</EmptyState> : null}
                {nodes.slice(0, 80).map((node) => (
                  <button key={node.id} type="button" onClick={() => void selectNode(nodes.indexOf(node))}>
                    <span style={{ background: STATE_COLOR[node.knowledge_state] ?? STATE_COLOR.UNKNOWN }} />
                    <strong>{node.text}</strong>
                    <small>{node.node_type} / {node.knowledge_state}</small>
                  </button>
                ))}
              </div>
            ) : (
              <Cosmograph
                className="cosmograph-canvas"
                points={graphNodes}
                links={graphEdges}
                pointIdBy="id"
                pointIndexBy="index"
                pointColorBy="color"
                pointSizeBy="size"
                pointLabelBy="label"
                linkSourceBy="source"
                linkTargetBy="target"
                linkSourceIndexBy="sourceIndex"
                linkTargetIndexBy="targetIndex"
                linkColorBy="color"
                linkWidthBy="width"
                linkStrengthBy="effective_weight"
                enableSimulation={!paused}
                simulationGravity={0.22}
                simulationRepulsion={0.95}
                simulationLinkDistance={42}
                preservePointPositionsOnDataUpdate
                pointSizeRange={POINT_SIZE_RANGE}
                linkWidthRange={LINK_WIDTH_RANGE}
                pointIncludeColumns={POINT_INCLUDE_COLUMNS}
                linkIncludeColumns={LINK_INCLUDE_COLUMNS}
                backgroundColor="#020305"
                fitViewOnInit
                renderHoveredPointRing
                hoveredPointCursor="pointer"
                selectPointOnClick="single"
                focusPointOnClick
                onPointClick={selectNode}
              />
            )}
          </div>

          <div className="grid cols-3">
            <Card title="Pulse">
              <div className="stack">
                <div className="row" style={{ justifyContent: "space-between" }}><span>Tick</span><span className="muted">{lastTick}</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Nodes</span><span className="muted">{nodes.length.toLocaleString()}</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Edges</span><span className="muted">{edges.length.toLocaleString()}</span></div>
              </div>
            </Card>
            <Card title="Knowledge State">
              <div className="stack">
                <div className="row" style={{ justifyContent: "space-between" }}><span>Know</span><Badge tone="ok">{counts.KNOW ?? 0}</Badge></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Uncertain</span><Badge tone="warn">{counts.UNCERTAIN ?? 0}</Badge></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Unknown</span><Badge>{counts.UNKNOWN ?? 0}</Badge></div>
              </div>
            </Card>
            <Card title="Add Memory Note">
              <form className="form" onSubmit={onRemember}>
                <Input value={note} onChange={(event) => setNote(event.target.value)} placeholder="Capture a memory note..." disabled={busy} />
                <Button type="submit" disabled={busy || !note.trim()}>{busy ? "Linking..." : "Remember"}</Button>
              </form>
              {lastIngest ? <p className="muted">Last document: {lastIngest.document_id}</p> : null}
              {message ? <p className="muted">{message}</p> : null}
            </Card>
          </div>
        </section>

        <aside className="grid">
          <Card title="Selected Belief">
            {selected ? (
              <div className="stack">
                <div className="row" style={{ gap: 12 }}>
                  <span className="icon-tile blue">{selected.node_type.slice(0, 2).toUpperCase()}</span>
                  <div>
                    <h3>{selected.text}</h3>
                    <p className="muted">{selected.id}</p>
                  </div>
                </div>
                <div className="divider" />
                <div className="row" style={{ justifyContent: "space-between" }}><span>State</span><Badge>{selected.knowledge_state}</Badge></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Confidence</span><span>{selected.confidence.toFixed(2)}</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Trust</span><span>{selected.trust.toFixed(2)}</span></div>
                <div className="row" style={{ justifyContent: "space-between" }}><span>Activation</span><span>{selected.activation.toFixed(2)}</span></div>
              </div>
            ) : <EmptyState>Select a node to inspect it.</EmptyState>}
          </Card>

          <Card title="Encoding">
            <div className="stack">
              <span><span className="status-dot ok" /> Color: know / uncertain / unknown</span>
              <span><span className="status-dot warn" /> Size: log activation</span>
              <span><span className="status-dot" /> Edge width: effective weight</span>
              <span><span className="status-dot ok" /> Warm edge: fast trace dominant</span>
              <span><span className="status-dot warn" /> Cool edge: slow trace dominant</span>
            </div>
          </Card>

          <Card title="Memory List">
            <div className="stack">
              {nodes.slice(0, 8).map((node) => (
                <button key={node.id} type="button" className="memory-row-button" onClick={() => void selectNode(nodes.indexOf(node))}>
                  <strong>{node.text}</strong>
                  <span>{node.node_type} / {node.knowledge_state}</span>
                </button>
              ))}
              {nodes.length === 0 ? <EmptyState>No graph nodes loaded.</EmptyState> : null}
            </div>
          </Card>
        </aside>
      </div>
    </AppShell>
  );
}
