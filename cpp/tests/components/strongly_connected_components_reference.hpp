/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/graph.hpp>

#include <algorithm>
#include <limits>
#include <span>
#include <stack>
#include <utility>
#include <vector>

namespace {

// Tarjan's strongly connected components algorithm.
// (https://en.wikipedia.org/wiki/Tarjan%27s_strongly_connected_components_algorithm)
template <typename vertex_t, typename edge_t>
std::vector<vertex_t> strongly_connected_components_reference(std::span<edge_t const> offsets,
                                                              std::span<vertex_t const> indices)
{
  using index_t                   = size_t;
  constexpr index_t invalid_index = std::numeric_limits<index_t>::max();

  auto num_vertices = static_cast<vertex_t>(offsets.size() - 1);

  std::vector<index_t> index(num_vertices, invalid_index);
  std::vector<index_t> lowlink(num_vertices, invalid_index);
  std::vector<bool> on_stack(num_vertices, false);
  std::stack<vertex_t> S{};
  index_t current_index{0};
  vertex_t next_component_id{0};

  std::vector<vertex_t> components(num_vertices, cugraph::invalid_component_id<vertex_t>::value);

  // Iterative DFS: recursion overflows the call stack on large graphs with deep DFS trees.
  std::vector<std::pair<vertex_t, edge_t>> call_stack{};  // (vertex, next edge to visit)

  auto visit = [&](vertex_t v) {
    index[v]   = current_index;
    lowlink[v] = current_index;
    ++current_index;
    S.push(v);
    on_stack[v] = true;
    call_stack.emplace_back(v, offsets[v]);
  };

  for (vertex_t root = 0; root < num_vertices; ++root) {
    if (index[root] != invalid_index) { continue; }
    visit(root);
    while (!call_stack.empty()) {
      auto& [v, e] = call_stack.back();
      if (e != offsets[v + 1]) {
        // Consider the next successor of v (outgoing edge)
        vertex_t w = indices[e];
        ++e;
        if (index[w] == invalid_index) {
          visit(w);
        } else if (on_stack[w]) {
          lowlink[v] = std::min(lowlink[v], index[w]);
        }
        continue;
      }

      // All successors of v are done; if v is a root node, pop the stack and assign component id
      auto u = v;
      call_stack.pop_back();
      if (lowlink[u] == index[u]) {
        vertex_t w;
        do {
          w = S.top();
          S.pop();
          on_stack[w]   = false;
          components[w] = next_component_id;
        } while (w != u);
        ++next_component_id;
      }
      if (!call_stack.empty()) {
        auto parent     = call_stack.back().first;
        lowlink[parent] = std::min(lowlink[parent], lowlink[u]);
      }
    }
  }

  return components;
}

}  // namespace
