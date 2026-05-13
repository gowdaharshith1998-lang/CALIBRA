# Memory Graph

Calibra v0.1.2 replaces the static memory diagram with a live graph stream.

## Architecture

```text
brain.heartbeat.runtime
  10Hz daemon thread
    -> graph/homeostasis ticks
    -> Benna-Fusi edge dynamics
    -> asyncio subscriber queues
      -> FastAPI /ws/memory
        -> Next.js /memory
          -> @cosmograph/react
```

The heartbeat starts with the local API by default. Use `--no-heartbeat` for debugging.

## Stream Contract

`/ws/memory` sends:

- `snapshot`: full graph state on connect.
- `delta`: tick updates with changed nodes, changed edges, and removed IDs.

The UI owns no durable memory state. It only mirrors the stream; the Python brain remains canonical.

## Visual Encoding

- Node color: `KNOW` green, `UNCERTAIN` amber, `UNKNOWN` gray.
- Node size: `log(activation + 1)`.
- Node opacity: `exp(-staleness)`.
- Edge width: `effective_weight * 5`.
- Edge color: warm when the fast trace dominates, cool when the slow trace dominates.

## Fallback

If WebGL is unavailable in the webview, the memory page renders a text-only memory list using the same WebSocket data.

## Performance

Cosmograph keeps the force simulation active with `simulationDecay={Number.POSITIVE_INFINITY}`. The target is 30fps for normal v0.1.2 graphs. The page includes a pause toggle for battery-sensitive or slower machines.
