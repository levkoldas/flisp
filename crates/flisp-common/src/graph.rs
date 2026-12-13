/// Visit strongly connected components of a dense directed graph in dependency-first
/// order. Edges must index `graph`. Iterative Tarjan traversal takes O(V + E) time
/// and O(V) scratch space, independent of the depth of the dependency chain.
/// [Tarjan, 1972](https://doi.org/10.1137/0201010)
pub fn for_each_component(graph: &[Vec<usize>], mut visit: impl FnMut(&[usize])) {
    const UNVISITED: usize = usize::MAX;
    const FINISHED: usize = usize::MAX - 1;
    struct Frame {
        vertex: usize,
        next_edge: usize,
        low: usize,
    }

    let mut index = vec![UNVISITED; graph.len()];
    let mut next_index = 0;
    let mut active = Vec::new();
    let mut dfs = Vec::new();
    let mut enter = |vertex, index: &mut [usize], active: &mut Vec<_>, dfs: &mut Vec<_>| {
        index[vertex] = next_index;
        active.push(vertex);
        dfs.push(Frame { vertex, next_edge: 0, low: next_index });
        next_index += 1;
    };

    for root in 0..graph.len() {
        if index[root] != UNVISITED {
            continue;
        }
        enter(root, &mut index, &mut active, &mut dfs);
        while let Some(frame) = dfs.last_mut() {
            if let Some(&edge) = graph[frame.vertex].get(frame.next_edge) {
                frame.next_edge += 1;
                match index[edge] {
                    UNVISITED => enter(edge, &mut index, &mut active, &mut dfs),
                    FINISHED => (),
                    earlier => frame.low = frame.low.min(earlier),
                }
                continue;
            }

            let frame = dfs.pop().unwrap();
            if frame.low == index[frame.vertex] {
                // Each vertex participates in this reverse scan only once.
                let begin = active.iter().rposition(|&v| v == frame.vertex).unwrap();
                let component = &active[begin..];
                for &vertex in component {
                    index[vertex] = FINISHED;
                }
                visit(component);
                active.truncate(begin);
            }
            if let Some(parent) = dfs.last_mut() {
                parent.low = parent.low.min(frame.low);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::for_each_component;

    #[test]
    fn emits_dependency_components_before_their_callers() {
        let graph = vec![vec![1, 2], vec![2, 3], vec![1, 3, 3], vec![3], vec![2], vec![]];
        let mut groups = Vec::new();
        for_each_component(&graph, |vertices| groups.push(vertices.to_vec()));
        assert_eq!(groups, [vec![3], vec![1, 2], vec![0], vec![4], vec![5]]);
    }

    #[test]
    fn handles_a_deep_call_chain_without_recursive_stack_frames() {
        let n = 32_768;
        let mut graph: Vec<_> = (1..n).map(|target| vec![target]).collect();
        graph.push(vec![]);
        let mut remaining = n;
        for_each_component(&graph, |vertices| {
            remaining -= 1;
            assert_eq!(vertices, [remaining]);
        });
        assert_eq!(remaining, 0);
    }
}
