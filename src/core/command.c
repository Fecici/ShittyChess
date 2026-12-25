#include "cli.h"

// hold data for commands to be checked against by the tokenizer and the getCommand (we check against name and return the cmd)
CommandAbstract cmds[] = {
    {.name = "help", .cmd = cmd_help},
    {.name = "undo", .cmd = cmd_undo},
    {.name = "u", .cmd = cmd_undo},
    {.name = "move", .cmd = cmd_move},
    {.name = "m", .cmd = cmd_move},
    {.name = "mv", .cmd = cmd_move},
    {.name = "perft", .cmd = cmd_perft},
    {.name = "children", .cmd = cmd_children},
    {.name = "quit", .cmd = cmd_quit},
    {.name = "q", .cmd = cmd_quit},
    {.name = "exit", .cmd = cmd_quit},
    {.name = "resign", .cmd = cmd_resign},
    {.name = "fen", .cmd = cmd_fen},
    {.name = "legal-moves", .cmd = cmd_moves},
    {.name = "lm", .cmd = cmd_moves},
    {.name = "history", .cmd = cmd_hist},
    {.name = "eval", .cmd = cmd_eval},
    {.name = "hash", .cmd = cmd_hash},
    {.name = "atk", .cmd = cmd_att},
    {.name = "pins", .cmd = cmd_pins},
    {.name = "checkers", .cmd = cmd_checkers},
    {.name = "board", .cmd = cmd_board},
    {.name = "engine", .cmd = cmd_engine}

};

static Game* game;  // this will hold the globals we need

/*
CMDS: 
help
fen <string> / startpos
d (display board)
moves (print legal moves in UCI)
perft <depth>
go <depth> or go movetime <ms>
undo / redo
history
eval - likely a 0 for now, or greedy. doesnt matter atm
hash (print zobrist)
att <sq> (print attacks to/from a square)
pins (print pinned pieces mask)
checkers (print checkers mask)
quit

command abstract wrapper mappings
cmd_undo      ---> void handleUndo(Board* b, Undo undo);
cmd_move      ---> void handleMakeMove(Board* b, Move move);
cmd_perft     ---> void handlePerft(Board* b);
cmd_children  ---> void handleChildren(Board* b);
cmd_quit      ---> void handleQuit();
cmd_resign    ---> void handleResign(Board* b);
cmd_help      ---> void prinHelp();
cmd_fen       ---> bool loadFromFen(Board* b, const char* fen);
cmd_moves     ---> void printLegalMoves(Board* b);
cmd_hist      ---> void printHistory(History* h);
cmd_eval      ---> void printEval(Board* b);
cmd_hash      ---> void printZobrist(Board* b);  // written in printUtils
cmd_att       ---> void printAttacksFromSquare(Board* b, Square sq);
cmd_pins      ---> void printPinsBitboards(Board* b);
cmd_checkers  ---> void printCheckersBitboards(Board* b);
cmd_board     ---> void printBoard(Board* b);  // written in printUtils

*/
void setCommandGame(Game* g) {
    game = g;
}

int getCommandCount(void) {
    return (int)(sizeof(cmds) / sizeof(CommandAbstract));
}

CommandAbstract* getCommand(char input[], int nCmds) {

    for (int i = 0; i < nCmds; i++) {
        if (strncmp(input, cmds[i].name, MAX_CMD_NAME) == 0) return &cmds[i];
    }

    return NULL;

}

int cmd_engine(int argc, char** argv) {

    Board* b = game->board;

    int depth = 5;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-d", 2) == 0) {
            if (i + 1 < argc) {
                depth = strtol(argv[++i], NULL, 10);
                if (depth <= 0 || depth > MAX_DEPTH) {
                    fprintf(stderr, "Error: Invalid depth: %d\n", depth);
                    return 1;
                }

                Move move = getEngineMove(b, depth);
                printf("%s -> %s\n", squareChar[getSrc(move)], squareChar[getDst(move)]);
                return 0;


            } else {
                fprintf(stderr, "-d option requires depth\n");
                return 1;
            }
        }
    }

    Move move = getEngineMove(b, depth);
    printf("%s -> %s\n", squareChar[getSrc(move)], squareChar[getDst(move)]);
    return 0;

}

// these handle the formatting and arg processing before calling the functions they map to
int cmd_undo(int argc, char** argv) {

    // uhhh so i guess the -f literally does nothing lmfao

    // only one flag
    bool force = false;

    Board* b = game->board;
    Undo64* stack = b->undoStack;
    unsigned int ply = b->ply;

    if (ply <= 0) {
        fprintf(stderr, "No moves to undo\n");
        return 1;
    }

    Undo64 undo = stack[--b->ply];
    if (argc <= 1) {
        
        // check that we can undo - would entail checking stack bounds pretty much
        if (handleUndo(b, undo)) {
            fprintf(stderr, "Failed to undo.");
            return 1;
        }
        printBoard(b);
        return 0;
    }

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-f", 2) != 0) {
            continue;
        }

        else {
            force = true;
        }
    }

    if (!force) {
        // check if we can undo
        if (handleUndo(b, undo)) {
            fprintf(stderr, "Failed to undo.");
            return 1;
        }
        printBoard(b);
        return 0;
    }

    else {
        // purely just to see what the effect of this undo struct would have on this board struct
        performUndo(b, undo);  // may or may not crash  // it crashed
    }

    printBoard(b);
    return 0;

}

int cmd_move(int argc, char** argv) {

    Board* b = game->board;

    bool force = false;
    bool visual = false;
    Move mv = NULL_MOVE;

    if (argc <= 1) {
        return 1;
    }

    for (int i = 2; i < argc; i++) {
        if (strncmp(argv[i], "-f", 2) == 0) {
            force = true;
        }

        else if (strncmp(argv[i], "-v", 2) == 0) {
            visual = true;
        }

        // else if (strncmp(argv[i], "-m", 2) == 0) {
        //     char* mvHex = argv[++i];
        //     // 
        //     mv = getMoveFromHex(mvHex);
        //     if (mv == NULL_MOVE) {
        //         fprintf(stderr, "Error: Invalid move hex: %s\n", mvHex);
        //         return 1;
        //     }
        // }
    }

    // move is given via -m
    if (mv != NULL_MOVE) {
        if (visual) {

            // perform visual cmd in move.c

            Undo64 undo = createUndo64(mv, b->gamestate);
            pushUndo64ToStack(b, undo);
            makeMove(b, mv);
            //printf("Visual move: %s\n", mvHex);
            printBoard(b);
            performUndo(b, undo);
            return 0;
        }

        if (!force) { 
            // idk lol
            // maybe another move.c wrapper here
            //check legal
            handleMakeMove(b, mv);
            printBoard(b);
            return 0;
        }
    }

    // move not given via -m
    // "move e2e4 -f -v -etc"
    char* strMove = argv[1];
    if (!validMoveNotation(strMove)) {
        fprintf(stderr, "Error: Invalid move notation: %s\n", strMove);
        return 1;
    };

    mv = getMoveFromNotation(b, strMove);  // set move

    if (mv == NULL_MOVE) {
        fprintf(stderr, "Error: Invalid Move: %s\n", strMove);
        return 1;
    }

    if (!force) {
        // checks legal
        handleMakeMove(b, mv);
        printBoard(b);
        return 0;
    }

    if (visual) {  // explicitly do not check legal
        makeMove(b, mv);
        printBoard(b);
        handleUndo(b, NULL_UNDO);  // undo the move we just made, NULL
        return 0;
    }

    else {
        makeMove(b, mv);
    }

    printBoard(b);
    return 0;
}

int cmd_perft(int argc, char** argv) {

    // get -n for depth, default 3 full moves
    // -i for iterative deepening, 
    int depth = 6;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-n", 2) == 0) {
            if (i + 1 < argc) {
                depth = strtol(argv[++i], NULL, 10);
                if (depth <= 0 || depth > MAX_DEPTH) {
                    fprintf(stderr, "Error: Invalid depth: %d\n", depth);
                    return 1;
                }

                perft_wrapper(game->board, depth);
                return 0;

            } else {
                fprintf(stderr, "Error: -n option requires a depth argument\n");
                return 1;
            }
        }

        if (strncmp(argv[i], "-i", 2) == 0) {
            if (i + 1 < argc) {
                depth = strtol(argv[++i], NULL, 10);
                if (depth <= 0 || depth > MAX_DEPTH) {
                    fprintf(stderr, "Error: Invalid depth: %d\n", depth);
                    return 1;
                }

            } else {
                fprintf(stderr, "Error: -i option requires a depth argument\n");
                return 1;
            }
            perft_iterativeDeepening(game->board, depth);
            return 0;
        }
    }

    perft_wrapper(game->board, depth);
    return 0;
}

int cmd_children(int argc, char** argv) {
    (void) argc;
    (void) argv;
    return 0;
}


int cmd_quit(int argc, char** argv) { 
    ///TODO: free heap

    (void) argc; 
    (void) argv; 
    handleQuit(); 
    return 0;
}

int cmd_resign(int argc, char** argv) {
    
    // -e print eval
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-e", 2) == 0) {
            int ev = evaluateBoard(game->board, 0);
            printf("Evaluation: %d\n", ev);
        }
    }

    handleResign(game->board);

    return 0;
}

int cmd_help(int argc, char** argv) {

    /*
    -a or default print all

    given a name, match to a cmd and print that.

    keep a repo of help tips owned by each cmd
    */
    (void) argc;
    (void) argv;
    return 0;
}
int cmd_fen(int argc, char** argv) {
    // --default, prints board fen, -l to load fen to board.

    if (argc <= 1) {
        char* fen = convertToFen(game->board);
        printf("%s\n", fen);
        free(fen);
        return 0;
    }

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--default", 9) == 0) {
            char* fen = convertToFen(game->board);
            printf("%s\n", fen);
            free(fen);
            return 0;
        }

        if (strncmp(argv[i], "-s", 2) == 0 || (strncmp(argv[i], "--start", 7) == 0)) {
            loadFromFen(game->board, startFen);
            printBoard(game->board);
            return 0;
        }

        if (strncmp(argv[i], "-n", 2) == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: -n option requires a number as argument\n");
                return 1;
            }

            int fenIndex = strtol(argv[++i], NULL, 10);
            if (fenIndex < 0 || fenIndex >= sizeOfTestFens) {
                fprintf(stderr, "Error: Invalid FEN index\n");
                return 1;
            }
            char* fen = (char*)testFens[fenIndex];
            loadFromFen(game->board, fen);
            printBoard(game->board);
            return 0;
        }

        if (strncmp(argv[i], "-l", 2) == 0) {
            if (i + 1 < argc) {
                char* fen = argv[++i];
                if (!validFen(fen)) {
                    fprintf(stderr, "Error: Invalid FEN string\n");
                    return 1;
                }
                loadFromFen(game->board, fen);
                printBoard(game->board);
                return 0;
            } else {
                fprintf(stderr, "Error: -l option requires a FEN string argument\n");
                return 1;
            }
        }
    }
    return 0;
}
int cmd_moves(int argc, char** argv) {
    
    ///TODO: define these print things
    // -pl pseudo-legal, -q/r/k/p/b/n to specify piece (default all), -src for square (eg a4, e5), --white or --black to specify colour, -s for square bitboard
    // idc about making this robust, -s has to come before the other guys, truly idc

    if (argc <= 1) {
        printLegalMoves(game->board, true);  ///TODO: define
        return 0;
    }

    bool printSquare = true;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-pl", 3) == 0) {
            // print pseudo-legal moves
            printPseudoLegalMoves(game->board, printSquare);   ///TODO: define
            return 0;
        }

        if (strncmp(argv[i], "-src", 4) == 0) {
            if (i + 1 < argc) {
                char* squareStr = argv[++i];
                if (!validSquareNotation(squareStr)) {  ///TODO: define this
                    fprintf(stderr, "Error: Invalid square notation: %s\n", squareStr);
                    return 1;
                }
                Square src = getSquareFromNotation(squareStr);  ///TODO: define this
                printLegalMovesFromSquare(game->board, src, printSquare);    ///TODO: define this
                return 0;
            } else {
                fprintf(stderr, "Error: -src option requires a square argument\n");
                return 1;
            }
        }

        if (strncmp(argv[i], "--white", 7) == 0) {
            printLegalMovesForColour(game->board, WHITE, printSquare);
            return 0;
        }
        if (strncmp(argv[i], "--black", 7) == 0) {
            printLegalMovesForColour(game->board, BLACK, printSquare);
            return 0;
        }

        if (strncmp(argv[i], "-ns", 3) == 0) {
            printSquare = false;
            continue;
        }
        if (strncmp(argv[i], "-p", 2) == 0) {
            if (i + 1 < argc) {
                char* pieceStr = argv[++i];
                if (!isValidPiece(pieceStr[0])) {
                    fprintf(stderr, "Error: Invalid piece specifier: %s\n", pieceStr);
                    return 1;
                }
                Piece piece = getPieceFromChar(pieceStr[0]);
                printLegalMovesForPiece(game->board, piece, printSquare);
                return 0;
            } else {
                fprintf(stderr, "Error: -p option requires a piece specifier argument\n");
                return 1;
            }
        }
    }

    return 0;
}
int cmd_hist(int argc, char** argv) {
    (void) argc;
    (void) argv;

    printHistory(game->board->undoStack, game->board->ply);
    return 0;
}
int cmd_eval(int argc, char** argv) {
    (void) argc;
    (void) argv;
    printEval(game->board);
    return 0;
}

int cmd_hash(int argc, char** argv) {
    (void) argc;
    (void) argv;

    printZobrist(game->board);
    
    return 0;
}

int cmd_att(int argc, char** argv) {
    (void) argc;
    (void) argv;
    return 0;
}
int cmd_pins(int argc, char** argv) {
    (void) argc;
    (void) argv;
    return 0;
}
int cmd_checkers(int argc, char** argv) {
    (void) argc;
    (void) argv;
    return 0;
}


int cmd_board(int argc, char** argv) {
    // for now

    // need to rewrite this piece of shit lmao

    if (argc <= 1) {
        printBoard(game->board);
        return 0;
    }

    Piece piece = EMPTY;  // default
    uint8_t pieceIndex = 0;
    uint64_t bitboard = 0;

    bool flag_b = false;
    bool flag_x = false;
    bool specifiedPiece = false;
    bool make_square = false;

    for (int i = 0; i < argc; i++) {

        if (strncmp(argv[i], "--default", 9) == 0) {
            printBoard(game->board);
            return 0;
        }

        if (strncmp(argv[i], "-z", 2) == 0) {
            printZobrist(game->board);
            return 0;
        }

        if (strncmp(argv[i], "-b", 2) == 0) {

            flag_b = true;
            continue;
        }

        // ply --ply
        if (strncmp(argv[i], "--ply", 5) == 0) {
            printf("Ply: %d\n", game->board->ply);
            return 0;
        }

        // print bitboard
        // check for piece specifier
        // check for -p flag
        if (strncmp(argv[i], "-bx", 3) == 0) {
            flag_b = true;
            flag_x = true;
            continue;
        }

        if (strncmp(argv[i], "-gns", 4) == 0) {
            printGameState(game->board, false);
            return 0;
        }

        if (strncmp(argv[i], "-g", 2) == 0) {
            printGameState(game->board, true);
            return 0;
        }
        
        if (flag_b) {
            if (strncmp(argv[i], "-p", 2) == 0) {
                if (i + 1 < argc) {
                    char* pieceStr = argv[++i];
                    if (!isValidPiece(pieceStr[0])) {
                        fprintf(stderr, "Error: Invalid piece specifier\n");
                        return 1;
                    }
                    piece = getPieceFromChar(pieceStr[0]);
                    pieceIndex = getBitboardIndex(piece);
                    bitboard = game->board->bitboards[pieceIndex];
                    specifiedPiece = true;
                } else {
                    fprintf(stderr, "Error: -p option requires a piece specifier argument\n");
                    return 1;
                }
            } else if (!flag_x && strncmp(argv[i], "-s", 2) == 0) {
                make_square = true;
                continue;
            }
        }
            
    }
    // if the user is retarded and puts in multiple flags, we let fate decide
    if (flag_b && !flag_x) {
        if (specifiedPiece) {
            printBitBoard(bitboard, getPieceNameFromIndex(pieceIndex), make_square);  // i fucking forgot to fix the name
            return 0;
        }
        
        printBitboards(game->board, make_square);
        return 0;

    } else if (flag_b && flag_x) {

        if (specifiedPiece) {
            printBitboardHex(bitboard, getPieceNameFromIndex(pieceIndex));
            return 0;
        }
        
        printBitboardHexAll(game->board);
        return 0;

    } else {
        fprintf(stderr, "Error: Invalid flag combination\n");
        return 1;
    }

    return 0;
}

void handleResign(Board* b) {

    // placeholder. optionally, show eval o resignation once that is implemented
    bool colourToMove = isBlackToMove(b->gamestate);
    if (colourToMove) {
        fprintf(stderr, "Black resigns. 1-0.\n");
    } else {
        fprintf(stderr, "White resigns. 0-1.\n");
    }
    exit(0);
}
