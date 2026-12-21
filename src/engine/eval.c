#include "eval.h"


int evaluateBoard(Board* b) {

    int perspective = isBlackToMove(b->gamestate) ? -1 : 1;
    // for now, just a simple material count. positive for white, negative for black. this is not a good eval, but it serves as a placeholder for now.
    int eval = 0;

    // difference in piece scores
    eval += pieceDifference(b);

    // difference in piece positioning (agnostic)
    eval += piecePositionScore(b);  // would need to update the phase counter by some metric


    #ifdef DEBUG

    printf("Total eval score: %d\n", eval);
    #endif

    return eval * perspective;  // why tf does engine play Ka6 when i add perspective what the fuck man
    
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