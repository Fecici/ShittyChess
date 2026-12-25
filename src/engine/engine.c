#include "engine.h"

int quiescenceSearch(int alpha, int beta, Board* b, int depthFromRoot) {

    // TODO: implement later
    return evaluateBoard(b, depthFromRoot);
}

int negaAlphaBeta(int alpha, int beta, int depth, Board* b) {

    if (depth == 0) {
        return quiescenceSearch(alpha, beta, b, depth);
    }

    int bestScore = SCORE_LOWER;

    Move move_list[MAX_MOVES] = {0};
    generate_moves(b, move_list);

    int i = 0;
    while (move_list[i] != NULL_MOVE) {

        Move move = move_list[i++];
        Undo64 undo = createUndo64(move, b->gamestate);

        makeMove(b, move);
        int score = -negaAlphaBeta(-beta, -alpha, depth - 1, b);        
        performUndo(b, undo);

        if (score > bestScore) {
            bestScore = score;

            if (score > alpha) {
                // alpha acts like max in minimax
                alpha = score;
            }
        }

        if (score >= beta) {
            return bestScore;  // fail soft beta-cutoff
        }
    }

    // there are no moves, need to check termination conds
    if (!i) {
        // TODO: check termination
        TerminalState state = kingInCheck(b, getColourToMove(b->gamestate)) ? CHECKMATE : STALEMATE;  // get state
        checkmateOrStalemateScore(state, &bestScore, depth);
    } 
    
    return bestScore;

}

int alphaBetaMax(int alpha, int beta, int depth, Board* b) {

    if (depth == 0) {
        return evaluateBoard(b, depth);
    }

    Move move_list[MAX_MOVES] = {0};
    generate_moves(b, move_list);
    int current_best = SCORE_LOWER;

    int i = 0;
    while (move_list[i] != NULL_MOVE) {
        Move move = move_list[i++];

        Undo64 undo = createUndo64(move, b->gamestate);

        makeMove(b, move);
        int score = alphaBetaMin(alpha, beta, depth - 1, b);
        performUndo(b, undo);

        if (score > current_best) {
            current_best = score;

            if (score > alpha) {
                alpha = score;
            }
        }

        if (score >= beta) {
            return score;
        }
    
    }

    return current_best;

}

int alphaBetaMin(int alpha, int beta, int depth, Board* b) {

    if (depth == 0) {
        return -evaluateBoard(b, depth);
    }

    Move move_list[MAX_MOVES] = {0};
    generate_moves(b, move_list);
    int current_best = SCORE_UPPER;

    int i = 0;
    while (move_list[i] != NULL_MOVE) {
        Move move = move_list[i++];
        Undo64 undo = createUndo64(move, b->gamestate);
        makeMove(b, move);
        int score = alphaBetaMax(alpha, beta, depth - 1, b);
        performUndo(b, undo);
    
        if (score < current_best) {

            current_best = score;

            if (score < beta) {
                beta = score;
            }
        }

        if (score <= alpha) {
            return score;
        }
    }

    return current_best;

}


Move getEngineMove(Board* b, int depth) {
    
    int current_best = SCORE_LOWER;

    Move move_list[MAX_MOVES] = {0};

    generate_moves(b, move_list);

    Move bestMove = move_list[0];

    int i = 0;

    //printf("curr beginning move: %d, %ull\n", i, bestMove);

    while (move_list[i] != NULL_MOVE) {

        //printf("%d\n", i);

        Move move = move_list[i++];
        Undo64 undo = createUndo64(move, b->gamestate);

        
        makeMove(b, move);
        int score = -negaAlphaBeta(SCORE_LOWER, SCORE_UPPER, depth, b);  // negate this because its now OTHER's turn
        performUndo(b, undo);
        
        if (score > current_best) {
            //printf("bestmove updated: %d, %ull\n", i, move);
            current_best = score;
            bestMove = move;
        }

    }

    return bestMove;
}
