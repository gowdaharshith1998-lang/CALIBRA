"use client";

import { useEffect, useRef } from "react";
import * as THREE from "three";

type LiveNode = {
  id: string;
  node_type: string;
  text: string;
  confidence: number;
  trust: number;
  phase: number;
};

type LiveEdge = {
  id: string;
  source_id: string;
  target_id: string;
  edge_type: string;
  weight: number;
  confidence: number;
};

type RenderNode = {
  position: THREE.Vector3;
  color: THREE.Color;
  node: LiveNode;
};

type Theme = {
  label: string;
  detail: string;
  color: string;
  center: readonly [number, number, number];
  spread: number;
};

type LayoutSummary = {
  nodeType: string;
  count: number;
};

const NODE_THEME: Record<string, Theme> = {
  belief: {
    label: "Beliefs",
    detail: "Claims and inferred memories",
    color: "#20d9ff",
    center: [-1.2, 0.5, 0.2],
    spread: 1.1,
  },
  evidence: {
    label: "Evidence",
    detail: "Sources and observations",
    color: "#f4a62a",
    center: [-1.65, -0.72, 0.3],
    spread: 1.0,
  },
  episode: {
    label: "Episodes",
    detail: "Events and temporal memories",
    color: "#ff7e2d",
    center: [1.42, -0.9, -0.22],
    spread: 0.94,
  },
  skill: {
    label: "Skills",
    detail: "Actions, routines, and capabilities",
    color: "#9a6cff",
    center: [1.7, 0.6, -0.16],
    spread: 0.94,
  },
  question: {
    label: "Questions",
    detail: "Open points and unknowns",
    color: "#e05aff",
    center: [-0.14, -0.2, 0.84],
    spread: 0.73,
  },
  contradiction: {
    label: "Contradictions",
    detail: "Conflicts and tensions",
    color: "#ff493f",
    center: [-0.2, -0.95, -0.4],
    spread: 0.7,
  },
  policy: {
    label: "Policy",
    detail: "Safety and governance constraints",
    color: "#3fb7ff",
    spread: 0.9,
    center: [0.4, 0.74, -0.2],
  },
  world: {
    label: "World Nodes",
    detail: "External facts and context",
    color: "#67d98f",
    center: [0.18, -0.32, -0.6],
    spread: 0.78,
  },
};

const DEFAULT_THEME: Theme = {
  label: "Memory Nodes",
  detail: "Miscellaneous memory entities",
  color: "#6d95ff",
  center: [0.0, 0.0, 0.0],
  spread: 0.92,
};

const LIVE_LABEL_CLASS_BY_TYPE = {
  belief: "hub",
  evidence: "chains",
  episode: "source",
  skill: "hub",
  question: "bridge",
  contradiction: "contradictions",
  policy: "traits",
  world: "traits",
};

type LiveKnowledgeGraphProps = {
  nodes: LiveNode[];
  edges: LiveEdge[];
  totalNodeCount: number;
  totalEdgeCount: number;
};

const FALLBACK_NODE_LIMIT = 180;
const LIVE_NODE_LIMIT = 260;
const LIVE_EDGE_LIMIT = 640;
const TAU = Math.PI * 2;

function seededUnit(seed: number): number {
  const next = (seed * 1664525 + 1013904223) >>> 0;
  return next / 4294967296;
}

function hashToSeed(input: string): number {
  let hash = 2166136261;
  for (let index = 0; index < input.length; index += 1) {
    hash ^= input.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function resolveTheme(nodeType: string): Theme {
  return NODE_THEME[nodeType] ?? DEFAULT_THEME;
}

function summarizeNodes(nodes: LiveNode[]): LayoutSummary[] {
  const counts = new Map<string, number>();
  for (const node of nodes) {
    const key = node.node_type || "unknown";
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([nodeType, count]) => ({ nodeType, count }));
}

export function LiveKnowledgeGraph(props: LiveKnowledgeGraphProps): JSX.Element {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const { nodes, edges, totalNodeCount, totalEdgeCount } = props;
  const useLiveData = nodes.length > 0;
  const topNodeTypes = summarizeNodes(nodes);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return undefined;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 100);
    camera.position.set(0, 0, 5.2);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    renderer.domElement.className = "live-graph-canvas";
    renderer.domElement.dataset.liveGraph = "true";
    host.prepend(renderer.domElement);

    const graph = new THREE.Group();
    scene.add(graph);
    scene.add(new THREE.AmbientLight(0x88b7ff, 0.55));

    const layoutNodes: RenderNode[] = [];
    const nodeById = new Map<string, number>();

    const addNode = (liveNode: LiveNode, index: number, total: number): void => {
      const theme = resolveTheme(liveNode.node_type);
      const seed = hashToSeed(`${liveNode.id}:${liveNode.text}:${index}`);
      const angle = seededUnit(seed) * TAU;
      const orbit = seededUnit(seed + 1) * theme.spread * (0.65 + 0.55 * (liveNode.confidence + liveNode.trust) + (index / Math.max(1, total)));
      const height = (seededUnit(seed + 2) - 0.5) * 1.45;
      const drift = (seededUnit(seed + 3) - 0.5) * 0.35;
      const position = new THREE.Vector3(
        theme.center[0] + Math.cos(angle) * orbit + Math.sin(angle * 1.47) * 0.18 + drift,
        theme.center[1] + Math.sin(angle * 1.3) * (orbit * 0.32) + height * 0.22,
        theme.center[2] + Math.sin(angle) * orbit * 0.66 + drift * -0.2,
      );
      const color = new THREE.Color(theme.color);
      color.multiplyScalar(0.87 + 0.13 * liveNode.trust);
      layoutNodes.push({
        position,
        color,
        node: liveNode,
      });
      nodeById.set(liveNode.id, layoutNodes.length - 1);
    };

    if (useLiveData) {
      const bySignal = [...nodes].sort(
        (a, b) => (b.trust + b.confidence) - (a.trust + a.confidence),
      );
      for (let i = 0; i < Math.min(LIVE_NODE_LIMIT, bySignal.length); i += 1) {
        addNode(bySignal[i], i, bySignal.length);
      }
    } else {
      const labels = Object.keys(NODE_THEME);
      const fallbackCount = Math.max(FALLBACK_NODE_LIMIT, Math.min(260, Math.max(110, totalNodeCount || 140)));
      for (let index = 0; index < fallbackCount; index += 1) {
        const nodeType = labels[index % labels.length];
        const theme = resolveTheme(nodeType);
        const synthetic = {
          id: `fallback-${index}`,
          node_type: nodeType,
          text: "memory",
          confidence: 0.5,
          trust: 0.5,
          phase: 0.0,
        };
        const seed = hashToSeed(`${nodeType}:${index}`);
        const angle = seededUnit(seed) * TAU;
        const orbit = theme.spread * (0.5 + seededUnit(seed + 1) * 0.95);
        const drift = (seededUnit(seed + 2) - 0.5) * 0.55;
        const z = (seededUnit(seed + 3) - 0.5) * 0.75;
        const position = new THREE.Vector3(
          theme.center[0] + Math.cos(angle) * orbit + drift,
          theme.center[1] + Math.sin(angle * 1.2) * (orbit * 0.6),
          theme.center[2] + Math.sin(angle * 0.8) * 0.52 + z,
        );
        const color = new THREE.Color(theme.color);
        layoutNodes.push({
          position,
          color,
          node: synthetic,
        });
        nodeById.set(synthetic.id, layoutNodes.length - 1);
      }
    }

    const nodePositions = new Float32Array(layoutNodes.length * 3);
    const nodeColors = new Float32Array(layoutNodes.length * 3);
    layoutNodes.forEach((item, index) => {
      nodePositions[index * 3] = item.position.x;
      nodePositions[index * 3 + 1] = item.position.y;
      nodePositions[index * 3 + 2] = item.position.z;
      nodeColors[index * 3] = item.color.r;
      nodeColors[index * 3 + 1] = item.color.g;
      nodeColors[index * 3 + 2] = item.color.b;
    });

    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute("position", new THREE.BufferAttribute(nodePositions, 3));
    pointGeometry.setAttribute("color", new THREE.BufferAttribute(nodeColors, 3));
    const pointMaterial = new THREE.PointsMaterial({
      size: 0.031,
      vertexColors: true,
      transparent: true,
      opacity: 0.94,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    graph.add(new THREE.Points(pointGeometry, pointMaterial));

    const linePositions: number[] = [];
    const lineColors: number[] = [];
    const connectedEdges = useLiveData ? edges : [];
    const inScopeEdges = useLiveData
      ? connectedEdges
          .filter((edge) => nodeById.has(edge.source_id) && nodeById.has(edge.target_id))
          .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      : [];
    const limit = Math.min(
      LIVE_EDGE_LIMIT,
      Math.max(160, Math.min(inScopeEdges.length || LIVE_NODE_LIMIT * 1.7, totalEdgeCount ? totalEdgeCount : inScopeEdges.length, 700)),
    );
    const sampledEdges = inScopeEdges.length > 0 ? inScopeEdges.slice(0, limit) : [];

    if (sampledEdges.length > 0) {
      for (const edge of sampledEdges) {
        const sourceIndex = nodeById.get(edge.source_id);
        const targetIndex = nodeById.get(edge.target_id);
        if (sourceIndex === undefined || targetIndex === undefined || sourceIndex === targetIndex) {
          continue;
        }
        const source = layoutNodes[sourceIndex];
        const target = layoutNodes[targetIndex];
        linePositions.push(source.position.x, source.position.y, source.position.z);
        linePositions.push(target.position.x, target.position.y, target.position.z);
        const blended = source.color.clone().lerp(target.color, 0.55);
        const confidence = Math.max(0.15, Math.min(1, Math.abs(edge.confidence)));
        blended.multiplyScalar(0.45 + confidence * 0.55);
        lineColors.push(blended.r, blended.g, blended.b, blended.r, blended.g, blended.b);
      }
    }

    if (linePositions.length === 0) {
      const pairCount = Math.max(110, Math.min(Math.round((layoutNodes.length * 1.2) + 12, 560));
      for (let index = 0; index < pairCount; index += 1) {
        const sourceIndex = Math.floor(seededUnit(hashToSeed(`fallback-${index}`)) * layoutNodes.length);
        const targetIndex = Math.floor(seededUnit(hashToSeed(`fallback-${index}:target`)) * layoutNodes.length);
        if (sourceIndex === targetIndex || sourceIndex >= layoutNodes.length || targetIndex >= layoutNodes.length) {
          continue;
        }
        const source = layoutNodes[sourceIndex];
        const target = layoutNodes[targetIndex];
        const color = source.color.clone().lerp(target.color, 0.5);
        linePositions.push(source.position.x, source.position.y, source.position.z);
        linePositions.push(target.position.x, target.position.y, target.position.z);
        lineColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      }
    }

    const lineGeometry = new THREE.BufferGeometry();
    if (linePositions.length > 0) {
      lineGeometry.setAttribute("position", new THREE.Float32BufferAttribute(linePositions, 3));
      lineGeometry.setAttribute("color", new THREE.Float32BufferAttribute(lineColors, 3));
    }
    const lineMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.28,
      blending: THREE.AdditiveBlending,
    });
    if (linePositions.length > 0) {
      graph.add(new THREE.LineSegments(lineGeometry, lineMaterial));
    }

    const core = new THREE.Mesh(
      new THREE.SphereGeometry(0.08, 24, 16),
      new THREE.MeshBasicMaterial({ color: "#20d9ff", transparent: true, opacity: 0.95 }),
    );
    graph.add(core);

    const pointer = { x: 0, y: 0 };
    const onPointerMove = (event: PointerEvent) => {
      const rect = host.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
      pointer.y = ((event.clientY - rect.top) / rect.height - 0.5) * 2;
    };
    host.addEventListener("pointermove", onPointerMove);

    const resize = () => {
      const width = Math.max(host.clientWidth, 1);
      const height = Math.max(host.clientHeight, 1);
      const narrow = width < 640;
      camera.aspect = width / height;
      camera.position.z = narrow ? 7.1 : 5.2;
      camera.updateProjectionMatrix();
      graph.scale.setScalar(narrow ? 0.66 : 1);
      graph.position.y = narrow ? 0.42 : 0;
      renderer.setSize(width, height, false);
    };
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();

    let frame = 0;
    let animationId = 0;
    const animate = () => {
      frame += 0.006;
      graph.rotation.y += 0.0012 + pointer.x * 0.00045;
      graph.rotation.x = Math.sin(frame) * 0.05 - pointer.y * 0.08;
      core.scale.setScalar(1 + Math.sin(frame * 5) * 0.12);
      renderer.render(scene, camera);
      animationId = requestAnimationFrame(animate);
    };
    animate();

    return () => {
      cancelAnimationFrame(animationId);
      observer.disconnect();
      host.removeEventListener("pointermove", onPointerMove);
      graph.traverse((object) => {
        const mesh = object as THREE.Mesh;
        mesh.geometry?.dispose?.();
        const material = mesh.material;
        if (Array.isArray(material)) {
          material.forEach((entry) => entry.dispose());
        } else {
          material?.dispose?.();
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [nodes, edges, totalNodeCount, totalEdgeCount, useLiveData]);

  const displayNodeCount = Math.max(totalNodeCount, nodes.length);
  const displayEdgeCount = Math.max(totalEdgeCount, edges.length);

  return (
    <div className="knowledge-graph" ref={hostRef} role="img" aria-label="Live 3D memory graph">
      {topNodeTypes.length > 0 ? (
        <>
          {topNodeTypes.map((item) => {
            const theme = resolveTheme(item.nodeType);
            const label = item.nodeType in LIVE_LABEL_CLASS_BY_TYPE ? item.nodeType : "hub";
            return (
              <div key={item.nodeType} className={`graph-label ${LIVE_LABEL_CLASS_BY_TYPE[label as keyof typeof LIVE_LABEL_CLASS_BY_TYPE] ?? "hub"}`}>
                {theme.label} <span>{theme.detail}</span>
              </div>
            );
          })}
        </>
      ) : (
        <>
          <div className="graph-label source">Source Clusters<span>Documents, files, APIs</span></div>
          <div className="graph-label contradictions">Contradictions<span>Conflicting claims need review</span></div>
          <div className="graph-label bridge">Bridge Notes<span>Cross-domain links and context</span></div>
          <div className="graph-label core">Memory Core<span>High-confidence facts and anchors</span></div>
          <div className="graph-label hub">Hub Cluster<span>Central concepts and memory summaries</span></div>
          <div className="graph-label traits">Agent Traits<span>Context and interaction history</span></div>
          <div className="graph-label chains">Skill Chains<span>Procedural and capability graphs</span></div>
        </>
      )}
      <div className="graph-stats">{displayNodeCount.toLocaleString()} nodes / {displayEdgeCount.toLocaleString()} edges</div>
    </div>
  );
}
