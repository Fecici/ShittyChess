#include "eval.h"
#include "legal.h"

int evaluateBoard(Board* b, int plyFromRoot) {

    int eval = 0;
    
    // sets eval and overrides other scores
    if (isCheckmateOrStalemate(b, &eval, plyFromRoot)) {

        // earlier mates scored higher (otherwise we are dependent on the moveorder)
        return eval;  // TODO: complete this and figure out semantics of this - ie, do i apply perspective here?
    }
    
    // difference in piece scores
    eval += pieceDifference(b);
    
    // difference in piece positioning (agnostic)
    eval += piecePositionScore(b);  // would need to update the phase counter by some metric
    
    
    #ifdef DEBUG
    
    printf("Total eval score: %d\n", eval);
    #endif
    
    int perspective = isBlackToMove(b->gamestate) ? -1 : 1;
    return eval * perspective;
    
}

void checkmateOrStalemateScore(TerminalState state, int* eval, int plyFromRoot) {

    // if it is X turn to play and the position is mate, it is bad for X
    // if X is white or black, both must return BAD (lower score)
    // the parity flipping in the search function is what makes this work
    // for either colour
    if (state == CHECKMATE) {

        *eval = SCORE_CHECKMATE - plyFromRoot;
        return;

    }

    *eval = 0;
    return;
}

bool isCheckmateOrStalemate(Board* b, int* eval, int depth) {

    // check ____mate, and return true

    Move list[MAX_MOVES] = {0};
    generate_moves(b, list);
    
    if (list[0]) return false;

    TerminalState state = kingInCheck(b, getColourToMove(b->gamestate)) ? CHECKMATE : STALEMATE;  // TODO: get terminal state

    if (state) {
        checkmateOrStalemateScore(state, eval, depth);
        return true;
    }

    return false;
}

int piecePositionScore(Board* b) {

    #ifdef DEBUG
    printf("\nPiece positional scores:\n");
    #endif

    int white = 0;
    int black = 0;

    int mg_white = 0;
    int mg_black = 0;
    int eg_white = 0;
    int eg_black = 0;

    int mg_phase = 0;

    for (int i = 0; i < 6; i++) {
        Bitboard bitboard = b->bitboards[i];


        while (bitboard) {

            mg_phase += phaseMarkers[i];  // add this many pieces to the phase marker

            uint64_t mask = bitboard & -bitboard;
            bitboard &= bitboard - 1;
            Square src = (Square) 56 ^ (Square) __builtin_ctzll(mask);  // get square (curr tables are upside down for me)

            mg_white += mg_heatmaps[i][src];
            eg_white += eg_heatmaps[i][src];

        }

    }

    for (int i = 0; i < 6; i++) {
        Bitboard bitboard = b->bitboards[i + 6];

        while (bitboard) {

            mg_phase += phaseMarkers[i];

            uint64_t mask = bitboard & -bitboard;
            bitboard &= bitboard - 1;
            Square src = (Square) __builtin_ctzll(mask);  // get square flipped (63 ^ 56 = 7)

            mg_black += mg_heatmaps[i][src];
            eg_black += eg_heatmaps[i][src];

        }
    }

    if (mg_phase > MAX_PHASE) mg_phase = MAX_PHASE;

    int eg_phase = MAX_PHASE - mg_phase;  // interpolate between them like a vectorspace line segment kind of thing

    white = (mg_white * mg_phase + eg_white * eg_phase) / MAX_PHASE;
    black = (mg_black * mg_phase + eg_black * eg_phase) / MAX_PHASE;

    #ifdef DEBUG

    printf("White positional: %d\n", white);
    printf("Black positional: %d\n", black);
    printf("Positional difference: %d\n", white - black);

    #endif

    return white - black;

}

int pieceDifference(Board* b) {

    #ifdef DEBUG

    printf("\nMaterial score:\n");
    #endif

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

    #ifdef DEBUG

    printf("White material: %d\n", white);
    printf("Black material: %d\n", black);
    printf("Material difference: %d\n", white - black);

    #endif

    return white - black;
}