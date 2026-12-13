use crate::{Game, initial, parse_uci, play};

pub(crate) fn replay(line: &str) -> Game {
    let mut game = initial();
    for text in line.split_whitespace() {
        let mv = parse_uci(&game, text).unwrap();
        assert!(play(&mut game, mv).is_some(), "{text} in {line}");
    }
    return game;
}
