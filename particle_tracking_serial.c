#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// Simulation Parameters
double L;                                  // Length of square domain
double DX;                                 // Physical grid spacing (dx = dy assumed)
int M;                                     // Number of particles in the simulation
int STEPS;                                 // Number of time steps
double DT;                                 // Time step size

// Physical Constants
const double K_RELAXATION = 0.5;           // Velocity relaxation coefficient
const double GRAVITY = -9.81;              // Gravitational acceleration
const double PI = 3.14159265358979323846;  // Value of Pi

typedef struct {
    double x, y;                           // Physical position coordinates
    double up_x, vp_y;                     // Velocity components
}Particle;

// Function declarations
void read_input();
double** allocate_2d_grid(int size);
void free_2d_grid(double** grid, int size);
double get_random_double(double a, double b);
FILE* create_output_file();
void write_particles_to_csv(FILE* file, Particle* particles, double time);
Particle* initialize_particles();
void generate_vortex_field(double** u, double** v, int N);
void evolve_particles(Particle* particles, double** u, double** v);


int main() {
    clock_t start = clock();  // Start timing

    read_input();
    srand(0); // reproducibility

    int N = (int)(L / DX) + 1;

    double** u = allocate_2d_grid(N);
    double** v = allocate_2d_grid(N);

    generate_vortex_field(u, v, N);

    FILE* file = create_output_file();

    Particle* particles = initialize_particles();
    write_particles_to_csv(file, particles, 0.0);

    for (int t=1; t<=STEPS; t++) {
        double timestamp = t * DT;
        evolve_particles(particles, u, v);
        write_particles_to_csv(file, particles, timestamp);
    }

    clock_t end = clock();  // End timing
    double time_taken = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Execution time: %.6f seconds\n", time_taken);

    printf("Program completed. Particle positions and velocities are stored in particle_data.csv\n");

    return 0;
}


void read_input() {
    FILE* file = fopen("input.txt", "r");
    if (file == NULL) {
        printf("Error: Could not open file.\n");
        return;
    }

    if (fscanf(file, "%lf", &L) != 1) {
        printf("Error reading L\n");
        return;
    }

    if (fscanf(file, "%lf", &DX) != 1) {
        printf("Error reading DX\n");
        return;
    }

    if (fscanf(file, "%d", &M) != 1) {
        printf("Error reading M\n");
        return;
    }

    if (fscanf(file, "%d", &STEPS) != 1) {
        printf("Error reading STEPS\n");
        return;
    }

    if (fscanf(file, "%lf", &DT) != 1) {
        printf("Error reading DT\n");
        return;
    }

    fclose(file);

    printf("Read input parameters\nL = %f, DX = %f, M = %d, STEPS = %d, DT = %f\n", L, DX, M, STEPS, DT);
}

double** allocate_2d_grid(int size) {
    if (size <= 0) return NULL;
    double** grid = (double**)malloc(sizeof(double*) * size);
    if (!grid) return NULL;
    for (int i=0; i<size; i++) {
        grid[i] = (double*)malloc(sizeof(double) * size);
        if (!grid[i]) {
            for (int k=0; k<i; k++) free(grid[k]);
            free(grid);
            return NULL;
        }
    }
    return grid;
}

void free_2d_grid(double** grid, int size) {
    if (!grid || size <= 0) return;
    for (int i=0; i<size; i++) free(grid[i]);
    free(grid);
}

double get_random_double(double a, double b) {
    double random = (double)rand() / RAND_MAX;
    return a + (b - a) * random;
}

FILE* create_output_file() {
    FILE* file = fopen("particle_data.csv", "w");
    if (file == NULL) {
        printf("Error: Could not open CSV file for writing.\n");
        return NULL;
    }
    fprintf(file, "Timestamp");
    for (int i=1; i<=M; i++) {
        fprintf(file, ",Particle %d", i);
    }
    fprintf(file, "\n");
    return file;
}

void write_particles_to_csv(FILE* file, Particle* particles, double time) {
    fprintf(file, "%f", time);
    for (int i=0; i<M; i++) {
        fprintf(file, ",\"(%f,%f,%f,%f)\"", particles[i].x, particles[i].y, particles[i].up_x, particles[i].vp_y);
    }
    fprintf(file, "\n");
}

Particle* initialize_particles() {
    Particle* particles = (Particle*)malloc(sizeof(Particle) * M);
    if (!particles) return NULL;
    for (int i=0; i<M; i++) {
        particles[i].x = get_random_double(0.0, (double)L);
        particles[i].y = get_random_double(0.0, (double)L);
        particles[i].up_x = get_random_double(-1.0, 1.0);
        particles[i].vp_y = get_random_double(-1.0, 1.0);
    }
    printf("Initialized particles with random positions and velocities.\n");
    return particles;
}

void generate_vortex_field(double** u, double** v, int N) {
    double r_core = 0.4 * L;    // Core radius (set to 40% of domain size)
    double omega = 50.0;        //Angular velocity (rigid body rotation)
    double x_center = L / 2.0;  
    double y_center = L / 2.0;
    double dx = DX;
    // Gamma for irrotational vortex region
    double gamma = 2.0 * PI * omega * r_core * r_core;

    for (int i=0; i<N; i++) {
        for (int j=0; j<N; j++) {
            double x = i * DX;
            double y = j * DX;
            double delta_x = x - x_center;
            double delta_y = y - y_center;
            double r = sqrt(delta_x * delta_x + delta_y * delta_y);

            if (r <= r_core) {
                // Rigid body rotation
                u[i][j] = -omega * delta_y;
                v[i][j] =  omega * delta_x;
            } else {
                if (r != 0) {
                    u[i][j] = -(gamma / (2*PI)) * (delta_y / (r * r));
                    v[i][j] =  (gamma / (2*PI)) * (delta_x / (r * r));                        
                } else {
                    u[i][j] = 0.0;
                    v[i][j] = 0.0;
                }
            }
        }
    }
    printf("Initialized vortex velocity field.\n");
}

void evolve_particles(Particle* particles, double** u, double** v) {
    for (int p=0; p<M; p++) {
        Particle* particle = &particles[p];

        double grid_x = particle->x / DX;
        double grid_y = particle->y / DX;
        int i_left = (int)floor(grid_x);
        int j_bottom = (int)floor(grid_y);
        int i_right, j_top;

        if (fabs(grid_x - i_left) < 1e-12) {
            i_right = i_left;
        } else {
            i_right = i_left + 1;
        }

        if (fabs(grid_y - j_bottom) < 1e-12) {
            j_top = j_bottom;
        } else {
            j_top = j_bottom + 1;
        }

        double xi_left = i_left * DX;
        double yj_bottom = j_bottom * DX;

        double tx = (particle->x - xi_left) / DX;
        double ty = (particle->y - yj_bottom) / DX;

        double u_interp, v_interp;
        if (i_left == i_right && j_bottom == j_top) {
            u_interp = u[i_left][j_bottom];
            v_interp = v[i_left][j_bottom];
        } else if (i_left == i_right) {
            u_interp = (1.0 - ty) * u[i_left][j_bottom] + ty * u[i_left][j_top];
            v_interp = (1.0 - ty) * v[i_left][j_bottom] + ty * v[i_left][j_top];
        } else if (j_bottom == j_top) {
            u_interp = (1.0 - tx) * u[i_left][j_bottom] + tx * u[i_right][j_bottom];
            v_interp = (1.0 - tx) * v[i_left][j_bottom] + tx * v[i_right][j_bottom];
        } else {
            // Full bilinear interpolation
            u_interp = (1.0 - tx) * (1.0 - ty) * u[i_left][j_bottom] + 
                       tx * (1.0 - ty) * u[i_right][j_bottom] + 
                       (1.0 - tx) * ty * u[i_left][j_top] + 
                       tx * ty * u[i_right][j_top];
            v_interp = (1.0 - tx) * (1.0 - ty) * v[i_left][j_bottom] + 
                       tx * (1.0 - ty) * v[i_right][j_bottom] + 
                       (1.0 - tx) * ty * v[i_left][j_top] + 
                       tx * ty * v[i_right][j_top];
        }

        double ax = K_RELAXATION * (u_interp - particle->up_x);
        double ay = K_RELAXATION * (v_interp - particle->vp_y) + GRAVITY;

        // Update particle velocity and particle positon (Forward Euler)
        particle->up_x += ax * DT;
        particle->vp_y += ay * DT;
        particle->x += particle->up_x * DT;
        particle->y += particle->vp_y * DT;

        // Periodic boundaries
        while(particle->x < 0.0) {
            particle->x += L;
        }
        while (particle->x > L) {
            particle->x -= L;
        }
        while (particle->y < 0.0) {
            particle->y += L;
        }
        while (particle->y > L) {
            particle->y -= L;
        }
    }
    // printf("Evolution of particles complete.\n");
}

