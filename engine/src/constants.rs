// 棋盘几何
pub const BOARD_WIDTH: i32 = 9;
pub const BOARD_HEIGHT: i32 = 10;
pub const SQUARE_COUNT: i32 = BOARD_WIDTH * BOARD_HEIGHT; // 90
pub const ACTION_SPACE_SIZE: usize = SQUARE_COUNT as usize * SQUARE_COUNT as usize; // 8100
pub const PIECE_TYPE_COUNT: usize = 14; //区分红黑方，每边7种类型

// 规则上限
pub const MAX_TOTAL_PLIES: u32 = 300;
pub const NO_CAPTURE_DRAW_PLIES: u32 = 120;
