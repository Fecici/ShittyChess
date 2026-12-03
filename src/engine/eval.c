#include "eval.h"


int evaluateBoard(Board* b) {
    // for now, just a simple material count. positive for white, negative for black. this is not a good eval, but it serves as a placeholder for now.

    int white = 0;

    int black = 0;

    for (int i = 0; i < 6; i++) {
        Bitboard bitboard = b->bitboards[i];
        int value = __builtin_popcountll(bitboard) * victim_value[i];
        white += value;
    }

    for (int i = 0; i < 6; i++) {
        Bitboard bitboard = b->bitboards[i + 6];
        int value = __builtin_popcountll(bitboard) * victim_value[i];
        black += value;
    }

    return white - black;
}