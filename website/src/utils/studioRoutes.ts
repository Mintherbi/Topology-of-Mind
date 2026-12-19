import { Graph, alg } from '@dagrejs/graphlib';
import type { Route, VisitorAtlas } from '../visitorClient';

export type StudioMode = 'point' | 'path' | 'draw';

export function pointRoute(id: number): Route {
  return { ids: [id], offsets: [0] };
}

export function createRouteBuilder(atlas: Pick<VisitorAtlas, 'edges'>) {
  const graph = new Graph({ directed: false });
  for (const edge of atlas.edges) graph.setEdge(String(edge.fromId), String(edge.toId), edge.length);
  const trees = new Map<number, ReturnType<typeof alg.dijkstra>>();

  return (waypoints: readonly number[]): Route => {
    if (!waypoints.length) throw new Error('Missing path start');
    const route = pointRoute(waypoints[0]);
    for (let index = 1; index < waypoints.length; index++) {
      const start = waypoints[index - 1];
      const end = waypoints[index];
      if (start === end) continue;
      let tree = trees.get(start);
      if (!tree) {
        tree = alg.dijkstra(graph, String(start), edge => Number(graph.edge(edge)), node => graph.nodeEdges(node)!);
        trees.set(start, tree);
      }
      const segment: number[] = [];
      for (let id = end; id !== start;) {
        const previous = tree[id]?.predecessor;
        if (previous === undefined) throw new Error('Disconnected response path');
        segment.push(id);
        id = Number(previous);
      }
      const offset = route.offsets[route.offsets.length - 1];
      for (const id of segment.reverse()) {
        route.ids.push(id);
        route.offsets.push(offset + tree[id].distance);
      }
    }
    return route;
  };
}