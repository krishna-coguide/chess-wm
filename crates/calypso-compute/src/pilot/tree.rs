//! Micro-tree decisions (stage 1 design (d)): a top-k expansion by the
//! policy over even plies, exact terminals at every node and minimax over
//! leaf values.

use super::selfplay::outcome;
use game::{Game, Move};
use std::io;

/// Plies of the 2-ply tree: our top 4, their top 2.
pub(super) const TWO_PLY: [usize; 2] = [4, 2];
/// Plies of the 4-ply tree: our top 4, their top 2, our top 2, their top 2.
pub(super) const FOUR_PLY: [usize; 4] = [4, 2, 2, 2];

// One position of a tree layer: its root, its parent's index in the layer
// above (the root's own index in the root layer), the move that reached it
// and its value for the root's mover, exact for a finished game.
struct Node {
    game: Game,
    root: usize,
    parent: usize,
    mv: Move,
    value: Option<f64>,
}

// Indices of the k highest legal scores, best first. Equal scores,
// including signed zeros, favor the lowest cell, as in game::choose.
pub(super) fn top(scores: &[f32], cells: &[u32], k: usize) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .expect("finite scores are comparable")
            .then_with(|| cells[a].cmp(&cells[b]))
    });
    order.truncate(k);
    return order;
}

// The top `k` children of every unfinished node in one `score` call, in
// node then policy order.
fn expand(
    roots: &[&Game],
    nodes: &[Node],
    k: usize,
    score: &mut impl FnMut(&[&Game], &[Vec<u32>]) -> io::Result<Vec<Vec<f32>>>,
) -> io::Result<Vec<Node>> {
    let open = (0..nodes.len())
        .filter(|&i| nodes[i].value.is_none())
        .collect::<Vec<_>>();
    let legal = open
        .iter()
        .map(|&i| game::legal_cells(&nodes[i].game))
        .collect::<Vec<_>>();
    let index = |cell: usize| u32::try_from(cell).expect("cells fit in u32");
    let cells = legal
        .iter()
        .map(|moves| moves.iter().map(|&(_, cell)| index(cell)).collect())
        .collect::<Vec<Vec<u32>>>();
    let games = open.iter().map(|&i| &nodes[i].game).collect::<Vec<_>>();
    let scores = score(&games, &cells)?;
    let mut children = Vec::new();
    for (((&i, moves), cells), row) in open.iter().zip(&legal).zip(&cells).zip(&scores) {
        let picks = top(row, cells, k).into_iter();
        children.extend(picks.map(|j| child(roots, nodes, i, moves[j].0)));
    }
    return Ok(children);
}

// Node `i` after the legal `mv`, exact as `exact` gives it.
fn child(roots: &[&Game], nodes: &[Node], i: usize, mv: Move) -> Node {
    let mut game = nodes[i].game.clone();
    game::play(&mut game, mv).expect("legal moves play");
    return Node {
        value: exact(roots[nodes[i].root], &game),
        game,
        root: nodes[i].root,
        parent: i,
        mv,
    };
}

/// The value of `game`, a position below `root`, when a forced ending or
/// claimable draw makes it exact: 1 or 0 for the root's mover winning or
/// losing, else ½.
pub(super) fn exact(root: &Game, game: &Game) -> Option<f64> {
    let us = root.board.side();
    return outcome(game).map(|end| match end.winner() {
        Some(side) => f64::from(u8::from(side == us)),
        None => 0.5,
    });
}

// Leaf values for every unfinished node of the last layer, then minimax up
// to the root's children: the max at the root mover's nodes, else the min.
fn back_up(
    roots: &[&Game],
    layers: &mut [Vec<Node>],
    leaf: &mut impl FnMut(&[&Game]) -> io::Result<Vec<f64>>,
) -> io::Result<()> {
    let last = layers.last_mut().expect("the root layer");
    let open = (0..last.len())
        .filter(|&i| last[i].value.is_none())
        .collect::<Vec<_>>();
    let games = open.iter().map(|&i| &last[i].game).collect::<Vec<_>>();
    let values = leaf(&games)?;
    for (&i, value) in open.iter().zip(values) {
        let node = &mut last[i];
        let ours = node.game.board.side() == roots[node.root].board.side();
        node.value = Some(if ours { value } else { 1.0 - value });
    }
    for d in (1..layers.len().strict_sub(1)).rev() {
        let (upper, lower) = layers.split_at_mut(d.strict_add(1));
        let nodes = &mut upper[d];
        let mut backed: Vec<Option<f64>> = vec![None; nodes.len()];
        for child in &lower[0] {
            let value = child.value.expect("every child has a value");
            let node = &nodes[child.parent];
            let ours = node.game.board.side() == roots[node.root].board.side();
            backed[child.parent] = Some(match backed[child.parent] {
                None => value,
                Some(best) if ours => best.max(value),
                Some(best) => best.min(value),
            });
        }
        // Finished nodes have no children and keep their exact values.
        for (node, value) in nodes.iter_mut().zip(backed) {
            node.value = node.value.or(value);
        }
    }
    return Ok(());
}

/// The value for the root's mover of each of the given legal `moves` of
/// every root, in move order, and whether the move mates now: after each
/// move, each ply of `widths` keeps the top-k replies as `decide` does,
/// with the same leaves and minimax.
pub(super) fn values(
    roots: &[&Game],
    moves: &[Vec<Move>],
    widths: &[usize],
    score: &mut impl FnMut(&[&Game], &[Vec<u32>]) -> io::Result<Vec<Vec<f32>>>,
    leaf: &mut impl FnMut(&[&Game]) -> io::Result<Vec<f64>>,
) -> io::Result<Vec<Vec<(f64, bool)>>> {
    let start = (0..roots.len())
        .map(|r| Node {
            game: roots[r].clone(),
            root: r,
            parent: r,
            mv: Move::NULL,
            value: None,
        })
        .collect::<Vec<_>>();
    let first = (0..roots.len())
        .flat_map(|r| moves[r].iter().map(move |&mv| (r, mv)))
        .map(|(r, mv)| child(roots, &start, r, mv))
        .collect();
    let mut layers = vec![start, first];
    for &k in widths {
        let children = expand(roots, layers.last().expect("the first layer"), k, score)?;
        layers.push(children);
    }
    back_up(roots, &mut layers, leaf)?;
    let mut rest = layers[1].iter().map(scored);
    return Ok(moves
        .iter()
        .map(|m| rest.by_ref().take(m.len()).collect())
        .collect());
}

/// One move per root, all live, and the policy's top move: a root with a
/// single legal move plays it without a tree. Otherwise each ply of
/// `widths` keeps the top-k legal moves by the last exit's raw scores of
/// `score` ([game][cell] at the given legal cells), one call per ply over
/// every unfinished node of every root. `leaf` gives the expected score
/// for the side to move of each unfinished node after the last ply, never
/// a finished one. Minimax takes the max at the root mover's nodes and the
/// min at the other's; the root plays the highest value, ties to the
/// higher policy score, except that a mate now beats a later one.
pub(super) fn decide(
    roots: &[&Game],
    widths: &[usize],
    score: &mut impl FnMut(&[&Game], &[Vec<u32>]) -> io::Result<Vec<Vec<f32>>>,
    leaf: &mut impl FnMut(&[&Game]) -> io::Result<Vec<f64>>,
) -> io::Result<Vec<(Move, Move)>> {
    let picks = roots
        .iter()
        .map(|root| match game::legal_moves(root).as_slice() {
            [mv] => Some((*mv, *mv)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let start = (0..roots.len())
        .filter(|&r| picks[r].is_none())
        .map(|r| Node {
            game: roots[r].clone(),
            root: r,
            parent: r,
            mv: Move::NULL,
            value: None,
        })
        .collect();
    let mut layers: Vec<Vec<Node>> = vec![start];
    for &k in widths {
        let children = expand(roots, layers.last().expect("the root layer"), k, score)?;
        layers.push(children);
    }
    back_up(roots, &mut layers, leaf)?;
    // Children follow their root in policy order, so the first is the
    // plain argmax.
    let mut children: Vec<Vec<(Move, (f64, bool))>> = vec![Vec::new(); roots.len()];
    for child in layers.get(1).into_iter().flatten() {
        children[child.root].push((child.mv, scored(child)));
    }
    return Ok(picks
        .into_iter()
        .zip(children)
        .map(|(pick, c)| {
            pick.unwrap_or_else(|| {
                let at = choose(&c.iter().map(|&(_, s)| s).collect::<Vec<_>>(), 0.0);
                return (c[at].0, c[0].0);
            })
        })
        .collect());
}

// A child's value and whether its move mates now.
fn scored(child: &Node) -> (f64, bool) {
    let value = child.value.expect("every child has a value");
    let mates = game::ending(&child.game).is_some_and(|end| end.winner().is_some());
    return (value, mates);
}

/// The index `decide` plays among candidates in policy order, from their
/// (value, mates now): the highest value, a mate now first among equals
/// (values are at most 1, a mate's), ties to the earlier. A `margin` above 0
/// leaves the first only for a mate now or a value at least `margin` above
/// the first's.
pub(super) fn choose(scored: &[(f64, bool)], margin: f64) -> usize {
    let mut at = 0;
    for (i, &s) in scored.iter().enumerate() {
        if s > scored[at] {
            at = i;
        }
    }
    let (value, mates) = scored[at];
    if mates || value - scored[0].0 >= margin {
        return at;
    }
    return 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    // Raw scores: the bonus of a listed UCI move plus the material the
    // mover keeps after the move, so captures and mates rank high.
    fn scores(games: &[&Game], cells: &[Vec<u32>], bonus: &[(&str, f32)]) -> Vec<Vec<f32>> {
        return games
            .iter()
            .zip(cells)
            .map(|(game, cells)| {
                let legal = game::legal_cells(game);
                assert_eq!(legal.len(), cells.len());
                let row = legal.iter().map(|&(mv, _)| {
                    let mut child = (*game).clone();
                    game::play(&mut child, mv).unwrap();
                    let kept = -i16::try_from(game::material_qsearch(&child)).unwrap();
                    let uci = mv.to_string();
                    let extra = bonus.iter().find(|(text, _)| *text == uci);
                    return f32::from(kept) + extra.map_or(0.0, |&(_, b)| b);
                });
                return row.collect();
            })
            .collect();
    }

    #[test]
    fn finds_mates_and_refutations() {
        for (fen, bonus, won, plain, pick) in [
            // Ra8 mates; the policy ranks it third. Every leaf reads as a
            // win, as Stockfish reads a mate in one: the mate now still wins
            // the tie.
            (
                "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
                &[("g1f1", 3000.0), ("g1h1", 2000.0)][..],
                true,
                "g1f1",
                "a1a8",
            ),
            // Qd5 hangs the queen to exd5.
            (
                "r5k1/5ppp/4p3/8/8/7P/5PP1/3Q2K1 w - - 0 1",
                &[("d1d5", 3000.0), ("d1d2", 2000.0)],
                false,
                "d1d5",
                "d1d2",
            ),
        ] {
            let root = game::from_fen(fen).unwrap();
            let roots = [&root, &root];
            for widths in [&TWO_PLY[..], &FOUR_PLY] {
                let mut calls = 0usize;
                let mut score = |games: &[&Game], cells: &[Vec<u32>]| {
                    calls = calls.strict_add(1);
                    return Ok(scores(games, cells, bonus));
                };
                let mut leaf = |games: &[&Game]| {
                    let values = games.iter().map(|game| {
                        assert!(outcome(game).is_none(), "{}", game.board);
                        assert_eq!(game.board.side(), root.board.side());
                        if won {
                            return 1.0;
                        }
                        return game::material_expected(game::material_qsearch(game));
                    });
                    return Ok(values.collect());
                };
                let picks = decide(&roots, widths, &mut score, &mut leaf).unwrap();
                assert_eq!(calls, widths.len(), "{fen}");
                for (chosen, top) in picks {
                    let found = (chosen.to_string(), top.to_string());
                    assert_eq!(found, (pick.into(), plain.into()), "{fen} {widths:?}");
                }
            }
        }
    }

    #[test]
    fn chooses_like_decide() {
        let (mate, win) = ((1.0, true), (1.0, false));
        for (scored, margin, expected) in [
            // A mate now beats an equal value and any margin.
            (&[win, (0.5, false), mate][..], 0.0, 2),
            (&[(0.5, false), mate], 0.9, 1),
            // A tie keeps the first, the policy argmax.
            (&[(0.6, false), (0.6, false)], 0.0, 0),
            (&[(0.5, false), (0.6, false), (0.6, false)], 0.0, 1),
            // The margin vetoes a small gain only.
            (&[(0.5, false), (0.51, false)], 0.02, 0),
            (&[(0.5, false), (0.53, false)], 0.02, 1),
        ] {
            assert_eq!(choose(scored, margin), expected, "{scored:?} {margin}");
        }
    }
}
