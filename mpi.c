#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <mpi.h>

#define CHECK_ALLOC(ptr) if (!(ptr)) { \
    perror("Memory allocation failed"); \
    exit(EXIT_FAILURE); \
}

#define ROWS 10000
#define COLUMNS 10000
#define MAX_VALUE 10
#define SPARSE_PROBABILITY 0.5

// Basic Matrix Multiplication
void multiply_matrices(int X[ROWS][COLUMNS], int Y[ROWS][COLUMNS], int C[ROWS][COLUMNS]) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLUMNS; j++) {
            C[i][j] = 0;
        }
    }

    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLUMNS; j++) {
            for (int k = 0; k < COLUMNS; k++) {
                C[i][j] += X[i][k] * Y[k][j];
            }
        }
    }
}

void generate_sparse_matrix(int matrix[ROWS][COLUMNS]) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLUMNS; j++) {
            if ((rand() % 100) < (SPARSE_PROBABILITY * 100)) {
                matrix[i][j] = rand() % MAX_VALUE + 1;
            }
            else {
                matrix[i][j] = 0;
            }
        }
    }
}

void compressMatrix(int matrix[ROWS][COLUMNS], int** B, int** C) {
    for (int i = 0; i < ROWS; i++) {
        int nonZeroCount = 0;

        for (int j = 0; j < COLUMNS; j++) {
            if (matrix[i][j] != 0) {
                nonZeroCount++;
            }
        }

        B[i] = (int*)malloc((nonZeroCount + 1) * sizeof(int));
        C[i] = (int*)malloc((nonZeroCount + 1) * sizeof(int));
        CHECK_ALLOC(B[i]);
        CHECK_ALLOC(C[i]);

        int index = 0;
        for (int j = 0; j < COLUMNS; j++) {
            if (matrix[i][j] != 0) {
                B[i][index] = matrix[i][j];
                C[i][index] = j;
                index++;
            }
        }
        B[i][index] = 0; // End marker for B
        C[i][index] = -1; // End marker for C
    }
}

void multiply_compressMatrix(int* B1[ROWS], int* C1[ROWS], int* B2[ROWS], int* C2[ROWS], int local_C[][COLUMNS], int start_row, int end_row) {
    for (int i = start_row; i < end_row; i++) {
        for (int k = 0; B1[i][k] != 0; k++) {
            int value = B1[i][k];
            int colIndex = C1[i][k];
            for (int l = 0; B2[colIndex][l] != 0; l++) {
                int value2 = B2[colIndex][l];
                int colIndex2 = C2[colIndex][l];
                local_C[i - start_row][colIndex2] += value * value2; // Adjust indexing for local_C
            }
        }
    }
}
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int(*X)[ROWS][COLUMNS] = malloc(sizeof(*X));
    CHECK_ALLOC(X);
    int(*Y)[ROWS][COLUMNS] = malloc(sizeof(*Y));
    CHECK_ALLOC(Y);
    int(*C)[ROWS][COLUMNS] = malloc(sizeof(*C));
    CHECK_ALLOC(C);
    srand(time(NULL));
        if (rank == 0) {
            generate_sparse_matrix(*X);
            generate_sparse_matrix(*Y);
        }

        MPI_Bcast(*X, ROWS * COLUMNS, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(*Y, ROWS * COLUMNS, MPI_INT, 0, MPI_COMM_WORLD);


        int* XB[ROWS];
        int* XC[ROWS];
        int* YB[ROWS];
        int* YC[ROWS];

        compressMatrix(*X, XB, XC);
        compressMatrix(*Y, YB, YC);

        int rows_per_process = ROWS / size; // Base number of rows for each process
        int remainder = ROWS % size; // Extra rows that need to be distributed

        // Calculate start and end rows
        int start_row = rank * rows_per_process + (rank < remainder ? rank : remainder);
        int end_row = start_row + rows_per_process + (rank < remainder ? 1 : 0);


        // Allocate local_C for this process
        int(*local_C)[COLUMNS] = malloc(sizeof(int) * (end_row - start_row) * COLUMNS);
        for (int i = 0; i < end_row - start_row; i++) {
            for (int j = 0; j < COLUMNS; j++) {
                local_C[i][j] = 0; // Initialize local_C to zero
            }
        }

        // Start timing
        double start_time = MPI_Wtime();

        multiply_compressMatrix(XB, XC, YB, YC, local_C, start_row, end_row);

        // End timing
        double end_time = MPI_Wtime();

        // Gather results at root process
        MPI_Gather(local_C, (end_row - start_row) * COLUMNS, MPI_INT, *C, (end_row - start_row) * COLUMNS, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            printf("Multiplication finished. Time taken: %f seconds.\n", end_time - start_time);
        }

        // Free allocated memory for compressed matrices
        for (int i = 0; i < ROWS; i++) {
            free(XB[i]);
            free(XC[i]);
            free(YB[i]);
            free(YC[i]);
        }
        free(local_C);
    
    free(*X);
    free(*Y);
    free(*C);

    MPI_Finalize();
    return 0;
}
