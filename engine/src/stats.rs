use std::sync::atomic::{AtomicU64, Ordering};

use crate::rule::{Color, GameStatus};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelfplayStatsSnapshot {
    pub games: u64,
    pub moves: u64,
    pub finished_moves: u64,
    pub red_wins: u64,
    pub black_wins: u64,
    pub draws: u64,
}

#[derive(Default)]
pub struct SelfplayStats {
    games: AtomicU64,
    moves: AtomicU64,
    finished_moves: AtomicU64,
    red_wins: AtomicU64,
    black_wins: AtomicU64,
    draws: AtomicU64,
}

impl SelfplayStats {
    pub fn record_move(&self) {
        self.moves.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_game(&self, plies: usize, status: GameStatus) {
        self.games.fetch_add(1, Ordering::Relaxed);
        self.finished_moves
            .fetch_add(plies as u64, Ordering::Relaxed);
        match status.winner() {
            Some(Color::Red) => self.red_wins.fetch_add(1, Ordering::Relaxed),
            Some(Color::Black) => self.black_wins.fetch_add(1, Ordering::Relaxed),
            None => self.draws.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub fn games_played(&self) -> u64 {
        self.games.load(Ordering::Relaxed)
    }

    pub fn moves_played(&self) -> u64 {
        self.moves.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> SelfplayStatsSnapshot {
        SelfplayStatsSnapshot {
            games: self.games.load(Ordering::Relaxed),
            moves: self.moves.load(Ordering::Relaxed),
            finished_moves: self.finished_moves.load(Ordering::Relaxed),
            red_wins: self.red_wins.load(Ordering::Relaxed),
            black_wins: self.black_wins.load(Ordering::Relaxed),
            draws: self.draws.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rule::GameStatusReason;

    #[test]
    fn records_moves_games_and_outcomes() {
        let stats = SelfplayStats::default();
        for _ in 0..10 {
            stats.record_move();
        }
        stats.record_game(
            30,
            GameStatus::Win {
                winner: Color::Red,
                reason: GameStatusReason::Checkmate,
            },
        );
        stats.record_game(
            41,
            GameStatus::Win {
                winner: Color::Black,
                reason: GameStatusReason::Checkmate,
            },
        );
        stats.record_game(
            50,
            GameStatus::Draw {
                reason: GameStatusReason::MaxNonCapture,
            },
        );

        assert_eq!(stats.games_played(), 3);
        assert_eq!(stats.moves_played(), 10);
        assert_eq!(
            stats.snapshot(),
            SelfplayStatsSnapshot {
                games: 3,
                moves: 10,
                finished_moves: 121,
                red_wins: 1,
                black_wins: 1,
                draws: 1,
            }
        );
    }
}
