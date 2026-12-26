
"use client";

import { useMemo, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  Handle,
  Position,
  Panel,
  useReactFlow,
  ReactFlowProvider,
  type Node,
  type Edge,
  type NodeProps,
} from "@xyflow/react";

import "@xyflow/react/dist/style.css";

import {
  Network,
  Maximize2,
  X,
  Info,
  GitBranch,
} from "lucide-react";

// --------------------------------------------------
// Types
// --------------------------------------------------

type GraphEntity = Record<string, any>;

type GraphData = {
  nodes: GraphEntity[];
  edges: GraphEntity[];
  statistics?: Record<string, any>;
};

type GraphExplorerProps = {
  graph: GraphData;
};

type GraphNodeData = {
  label: string;
  type: string;
  color: string;
  isHub: boolean;
  labelSide: "left" | "right";
  description?: string;
  original: GraphEntity;
  [key: string]: any;
};

// --------------------------------------------------
// Visual configuration
// --------------------------------------------------

const ENTITY_STYLES: Record<
  string,
  { color: string; label: string; isHub: boolean }
> = {
  occupation: {
    color: "#a78bfa",
    label: "Occupation",
    isHub: true,
  },
  software_skill: {
    color: "#34d399",
    label: "Software Skill",
    isHub: true,
  },
  software: {
    color: "#34d399",
    label: "Software",
    isHub: true,
  },
  competency: {
    color: "#f8fafc",
    label: "Competency",
    isHub: false,
  },
  category: {
    color: "#fbbf24",
    label: "Category",
    isHub: true,
  },
  unknown: {
    color: "#94a3b8",
    label: "Entity",
    isHub: false,
  },
};

// --------------------------------------------------
// Data normalization
// --------------------------------------------------

function normalizeType(value: unknown): string {
  const type = String(value || "unknown")
    .toLowerCase()
    .replaceAll("-", "_")
    .replaceAll(" ", "_");

  if (type.includes("occupation")) return "occupation";
  if (type.includes("software_skill")) return "software_skill";
  if (type.includes("software")) return "software";
  if (type.includes("competency")) return "competency";
  if (type.includes("category")) return "category";

  return "unknown";
}

function getNodeLabel(item: GraphEntity): string {
  return String(
    item.label ??
      item.name ??
      item.title ??
      item.competencyText ??
      item.id ??
      "Unnamed entity"
  );
}

function getNodeDescription(item: GraphEntity): string {
  return String(
    item.description ??
      item.competencyText ??
      item.definition ??
      item.text ??
      ""
  );
}

function getNodeType(item: GraphEntity): string {
  return normalizeType(
    item.type ??
      item.entity_type ??
      item.node_type ??
      item.category
  );
}

function getEdgeSource(edge: GraphEntity): string {
  return String(
    edge.source ??
      edge.from ??
      edge.source_id ??
      edge.subject ??
      ""
  );
}

function getEdgeTarget(edge: GraphEntity): string {
  return String(
    edge.target ??
      edge.to ??
      edge.target_id ??
      edge.object ??
      ""
  );
}

function getEdgeLabel(edge: GraphEntity): string {
  return String(
    edge.relation ??
      edge.label ??
      edge.predicate ??
      edge.type ??
      ""
  ).replaceAll("_", " ");
}

// --------------------------------------------------
// Force-directed layout
// --------------------------------------------------

function calculateLayout(
  nodes: GraphEntity[],
  edges: GraphEntity[]
) {
  const width = 1250;
  const height = 750;

  const centerX = width / 2;
  const centerY = height / 2;

  const nodeMap = new Map<string, any>();

  nodes.forEach((node, index) => {
    const id = String(node.id);
    const type = getNodeType(node);
    const config = ENTITY_STYLES[type] ?? ENTITY_STYLES.unknown;

    const angle = (index / Math.max(nodes.length, 1)) * Math.PI * 2;
    const radius = 180 + (index % 3) * 65;

    nodeMap.set(id, {
      id,
      x: centerX + Math.cos(angle) * radius,
      y: centerY + Math.sin(angle) * radius,
      vx: 0,
      vy: 0,
      type,
      color: config.color,
      isHub: config.isHub,
      original: node,
    });
  });

  const validEdges = edges
    .map((edge) => ({
      source: getEdgeSource(edge),
      target: getEdgeTarget(edge),
      original: edge,
    }))
    .filter(
      (edge) =>
        nodeMap.has(edge.source) &&
        nodeMap.has(edge.target) &&
        edge.source !== edge.target
    );

  // Degree centrality: highly connected entities become central.
  const degrees = new Map<string, number>();

  validEdges.forEach((edge) => {
    degrees.set(
      edge.source,
      (degrees.get(edge.source) ?? 0) + 1
    );

    degrees.set(
      edge.target,
      (degrees.get(edge.target) ?? 0) + 1
    );
  });

  // Force simulation.
  // Limited to a moderate number of nodes for browser performance.
  const simulationNodes = Array.from(nodeMap.values());

  for (let iteration = 0; iteration < 160; iteration++) {
    const forces = new Map<
      string,
      { x: number; y: number }
    >();

    simulationNodes.forEach((node) => {
      forces.set(node.id, { x: 0, y: 0 });
    });

    // Repulsion between nodes.
    for (let i = 0; i < simulationNodes.length; i++) {
      for (let j = i + 1; j < simulationNodes.length; j++) {
        const a = simulationNodes[i];
        const b = simulationNodes[j];

        const dx = a.x - b.x;
        const dy = a.y - b.y;

        const distanceSquared = dx * dx + dy * dy + 100;
        const distance = Math.sqrt(distanceSquared);

        const strength = 4200 / distanceSquared;

        const fx = (dx / distance) * strength;
        const fy = (dy / distance) * strength;

        const forceA = forces.get(a.id)!;
        const forceB = forces.get(b.id)!;

        forceA.x += fx;
        forceA.y += fy;

        forceB.x -= fx;
        forceB.y -= fy;
      }
    }

    // Attraction between connected nodes.
    validEdges.forEach((edge) => {
      const source = nodeMap.get(edge.source);
      const target = nodeMap.get(edge.target);

      const dx = target.x - source.x;
      const dy = target.y - source.y;

      const distance = Math.sqrt(dx * dx + dy * dy) + 0.01;

      const desiredDistance =
        source.isHub && target.isHub ? 190 : 125;

      const strength =
        (distance - desiredDistance) * 0.0025;

      const fx = (dx / distance) * strength;
      const fy = (dy / distance) * strength;

      forces.get(source.id)!.x += fx;
      forces.get(source.id)!.y += fy;

      forces.get(target.id)!.x -= fx;
      forces.get(target.id)!.y -= fy;
    });

    // Pull nodes gently toward the center.
    simulationNodes.forEach((node) => {
      const force = forces.get(node.id)!;

      force.x += (centerX - node.x) * 0.0008;
      force.y += (centerY - node.y) * 0.0008;

      // High-degree nodes have a slightly stronger central attraction.
      const degree = degrees.get(node.id) ?? 0;
      const centrality = Math.min(degree * 0.00015, 0.002);

      force.x += (centerX - node.x) * centrality;
      force.y += (centerY - node.y) * centrality;

      node.vx = (node.vx + force.x) * 0.78;
      node.vy = (node.vy + force.y) * 0.78;

      node.x += node.vx;
      node.y += node.vy;
    });
  }

  return {
    positions: nodeMap,
    validEdges,
  };
}

// --------------------------------------------------
// Custom graph node
// --------------------------------------------------

function EntityNode({
  data,
  selected,
}: NodeProps<Node<GraphNodeData>>) {
  const size = data.isHub ? 22 : 9;

  return (
    <div
      className={`relative flex h-9 items-center gap-2 ${
        data.labelSide === "left"
          ? "flex-row-reverse"
          : "flex-row"
      }`}
      style={{
        width: 270,
      }}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!border-0 !bg-transparent"
      />

      {/* Circular node */}
      <div
        className="relative z-10 shrink-0 rounded-full transition-all duration-200"
        style={{
          width: size,
          height: size,
          backgroundColor: data.color,
          boxShadow: selected
            ? `0 0 0 5px ${data.color}35, 0 0 22px ${data.color}80`
            : data.isHub
              ? `0 0 15px ${data.color}55`
              : "0 0 5px rgba(255,255,255,0.3)",
        }}
      />

      {/* Entity label */}
      <span
        className={`max-w-[220px] truncate text-[12px] leading-4 transition-colors ${
          data.isHub
            ? "font-semibold text-white"
            : "font-normal text-slate-200"
        }`}
        style={{
          color: data.isHub ? data.color : "#e2e8f0",
          textAlign: data.labelSide === "left" ? "right" : "left",
        }}
        title={data.label}
      >
        {data.label}
      </span>

      <Handle
        type="source"
        position={Position.Right}
        className="!border-0 !bg-transparent"
      />
    </div>
  );
}

const nodeTypes = {
  entity: EntityNode,
};

// --------------------------------------------------
// Graph toolbar
// --------------------------------------------------

function GraphToolbar() {
  const { fitView } = useReactFlow();

  return (
    <Panel position="top-right">
      <button
        onClick={() =>
          fitView({
            padding: 0.15,
            duration: 500,
          })
        }
        className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#172342] px-3 py-2 text-xs text-slate-300 shadow-lg transition hover:bg-[#26385e] hover:text-white"
      >
        <Maximize2 size={14} />
        Fit graph
      </button>
    </Panel>
  );
}

// --------------------------------------------------
// Graph canvas
// --------------------------------------------------

function GraphCanvas({
  graph,
  onSelect,
}: {
  graph: GraphData;
  onSelect: (node: GraphEntity | null) => void;
}) {
  const { nodes, edges } = useMemo(() => {
    const validNodes = Array.isArray(graph.nodes)
      ? graph.nodes
      : [];

    const validEdges = Array.isArray(graph.edges)
      ? graph.edges
      : [];

    const uniqueNodes = new Map<string, GraphEntity>();

    validNodes.forEach((item, index) => {
      const id = String(
        item.id ?? item.uri ?? item.name ?? `node-${index}`
      );

      if (!uniqueNodes.has(id)) {
        uniqueNodes.set(id, {
          ...item,
          id,
        });
      }
    });

    const nodeItems = Array.from(uniqueNodes.values());

    const { positions, validEdges: normalizedEdges } =
      calculateLayout(nodeItems, validEdges);

    const flowNodes: Node<GraphNodeData>[] = nodeItems.map(
      (item) => {
        const id = String(item.id);
        const position = positions.get(id)!;

        const labelSide =
          position.x > 625 ? "left" : "right";

        return {
          id,
          type: "entity",
          position: {
            x: position.x - (labelSide === "left" ? 270 : 0),
            y: position.y - 18,
          },
          data: {
            label: getNodeLabel(item),
            type: position.type,
            color: position.color,
            isHub: position.isHub,
            labelSide,
            description: getNodeDescription(item),
            original: item,
          },
        };
      }
    );

    const nodeIds = new Set(
      flowNodes.map((node) => node.id)
    );

    const flowEdges: Edge[] = normalizedEdges
      .map((edge, index) => ({
        id: String(edge.original.id ?? `edge-${index}`),
        source: edge.source,
        target: edge.target,
        type: "bezier",
        animated: false,
        style: {
          stroke: "#647da9",
          strokeWidth: 1,
          opacity: 0.27,
        },
        interactionWidth: 12,
      }))
      .filter(
        (edge) =>
          nodeIds.has(edge.source) &&
          nodeIds.has(edge.target)
      );

    return {
      nodes: flowNodes,
      edges: flowEdges,
    };
  }, [graph]);

  return (
    <div className="relative h-[680px] w-full overflow-hidden bg-[#14213f]">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{
          padding: 0.12,
          maxZoom: 1,
        }}
        minZoom={0.1}
        maxZoom={2}
        onNodeClick={(_, node) =>
          onSelect(node.data.original)
        }
        onPaneClick={() => onSelect(null)}
        proOptions={{
          hideAttribution: true,
        }}
        defaultEdgeOptions={{
          type: "bezier",
        }}
      >
        <Background
          color="#26395f"
          gap={30}
          size={1}
        />

        <Controls
          showInteractive={false}
          className="!overflow-hidden !rounded-lg !border !border-white/10 !bg-[#172342] [&>button]:!border-white/10 [&>button]:!bg-[#172342] [&>button]:!fill-slate-300 [&>button:hover]:!bg-[#26385e]"
        />

        <MiniMap
          pannable
          zoomable
          nodeColor={(node) =>
            (node.data as GraphNodeData)?.color ?? "#64748b"
          }
          maskColor="rgba(10,20,42,0.75)"
          className="!border !border-white/10 !bg-[#172342]"
        />

        <GraphToolbar />
      </ReactFlow>

      {/* Graph explanation */}
      <div className="pointer-events-none absolute bottom-5 left-5 max-w-[260px] rounded-lg border border-white/10 bg-[#101c36]/90 p-3 backdrop-blur">
        <p className="text-[11px] leading-5 text-slate-300">
          Explore the relationships between occupations,
          software skills and competencies.
          Click on a node to inspect its information.
        </p>
      </div>
    </div>
  );
}

// --------------------------------------------------
// Entity details
// --------------------------------------------------

function EntityDetails({
  entity,
  onClose,
}: {
  entity: GraphEntity;
  onClose: () => void;
}) {
  const type = getNodeType(entity);
  const config =
    ENTITY_STYLES[type] ?? ENTITY_STYLES.unknown;

  const excluded = new Set([
    "id",
    "label",
    "name",
    "title",
    "type",
    "entity_type",
    "node_type",
    "description",
    "competencyText",
    "text",
  ]);

  const details = Object.entries(entity).filter(
    ([key, value]) =>
      !excluded.has(key) &&
      value !== null &&
      value !== undefined &&
      typeof value !== "object"
  );

  return (
    <aside className="w-full shrink-0 border-t border-white/10 bg-[#111d38] p-5 lg:w-[300px] lg:border-l lg:border-t-0">
      <div className="mb-5 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Info size={16} className="text-blue-400" />
          <h4 className="text-sm font-semibold text-white">
            Entity details
          </h4>
        </div>

        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
          aria-label="Close entity details"
        >
          <X size={16} />
        </button>
      </div>

      <span
        className="inline-flex rounded-md px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider"
        style={{
          color: config.color,
          backgroundColor: `${config.color}20`,
        }}
      >
        {config.label}
      </span>

      <h3 className="mt-3 break-words text-base font-semibold leading-6 text-white">
        {getNodeLabel(entity)}
      </h3>

      {getNodeDescription(entity) && (
        <p className="mt-3 text-xs leading-6 text-slate-400">
          {getNodeDescription(entity)}
        </p>
      )}

      <div className="mt-5 space-y-3">
        <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
          Properties
        </p>

        {details.length === 0 ? (
          <p className="text-xs text-slate-500">
            No additional properties.
          </p>
        ) : (
          details.map(([key, value]) => (
            <div
              key={key}
              className="border-b border-white/5 pb-2"
            >
              <p className="text-[10px] uppercase text-slate-500">
                {key.replaceAll("_", " ")}
              </p>

              <p className="mt-1 break-words text-xs text-slate-300">
                {String(value)}
              </p>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}

// --------------------------------------------------
// Main component
// --------------------------------------------------

function GraphExplorerContent({
  graph,
}: GraphExplorerProps) {
  const [selectedEntity, setSelectedEntity] =
    useState<GraphEntity | null>(null);

  const nodes = Array.isArray(graph?.nodes)
    ? graph.nodes
    : [];

  const edges = Array.isArray(graph?.edges)
    ? graph.edges
    : [];

  const typeCounts = useMemo(() => {
    const counts: Record<string, number> = {};

    nodes.forEach((node) => {
      const type = getNodeType(node);
      counts[type] = (counts[type] ?? 0) + 1;
    });

    return counts;
  }, [nodes]);

  const legend = [
    "occupation",
    "software_skill",
    "competency",
    "category",
  ];

  return (
    <section className="overflow-hidden rounded-2xl border border-white/10 bg-[#101c36] shadow-2xl">
      {/* Header */}
      <div className="border-b border-white/10 px-5 py-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-500/10 p-3">
              <Network
                size={20}
                className="text-blue-400"
              />
            </div>

            <div>
              <h3 className="font-semibold text-white">
                Knowledge Graph
              </h3>

              <p className="mt-1 text-xs text-slate-400">
                Interactive network of occupations and skills
              </p>
            </div>
          </div>

          <div className="flex gap-3">
            <div className="rounded-lg border border-white/10 bg-[#172342] px-4 py-2">
              <p className="text-[10px] text-slate-500">
                Entities
              </p>
              <p className="text-lg font-bold text-white">
                {nodes.length}
              </p>
            </div>

            <div className="rounded-lg border border-white/10 bg-[#172342] px-4 py-2">
              <p className="text-[10px] text-slate-500">
                Relations
              </p>
              <p className="text-lg font-bold text-white">
                {edges.length}
              </p>
            </div>
          </div>
        </div>

        {/* Legend */}
        <div className="mt-5 flex flex-wrap gap-x-6 gap-y-3">
          {legend.map((type) => {
            const config = ENTITY_STYLES[type];

            return (
              <div
                key={type}
                className="flex items-center gap-2"
              >
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{
                    backgroundColor: config.color,
                    boxShadow: `0 0 8px ${config.color}80`,
                  }}
                />

                <span className="text-xs text-slate-300">
                  {config.label}
                </span>

                <span className="text-[10px] text-slate-500">
                  {typeCounts[type] ?? 0}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Graph */}
      {nodes.length === 0 ? (
        <div className="flex h-[400px] flex-col items-center justify-center text-center">
          <Network
            size={38}
            className="mb-4 text-slate-600"
          />

          <h4 className="font-medium text-slate-300">
            No graph data
          </h4>

          <p className="mt-2 text-xs text-slate-500">
            The API did not return graph nodes.
          </p>
        </div>
      ) : (
        <div className="flex flex-col lg:flex-row">
          <div className="min-w-0 flex-1">
            <GraphCanvas
              graph={graph}
              onSelect={setSelectedEntity}
            />
          </div>

          {selectedEntity && (
            <EntityDetails
              entity={selectedEntity}
              onClose={() => setSelectedEntity(null)}
            />
          )}
        </div>
      )}

      {/* Footer */}
      <div className="flex flex-wrap items-center gap-2 border-t border-white/10 px-5 py-3 text-[10px] text-slate-500">
        <GitBranch size={13} />
        <span>Force-directed layout</span>
        <span>·</span>
        <span>Scroll to zoom</span>
        <span>·</span>
        <span>Drag to move nodes</span>
        <span>·</span>
        <span>Click a node to inspect</span>
      </div>
    </section>
  );
}

export default function GraphExplorer({
  graph,
}: GraphExplorerProps) {
  return (
    <ReactFlowProvider>
      <GraphExplorerContent graph={graph} />
    </ReactFlowProvider>
  );
}
