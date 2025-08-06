#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stddef.h>
#include <string.h>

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


// MPI Custom Datatype for Particle
MPI_Datatype mpi_particle_type;

// Linked list for outstanding non-blocking sends
typedef struct SendNode {
    MPI_Request request;                   // The MPI_Request for the send operation
    Particle* data_buffer;                 // Pointer to the particle data buffer for this send
    struct SendNode* next;                 // Pointer to the next node in the list
} SendNode;

typedef struct {
    SendNode* head;
    SendNode* tail;
    int count;                              // Number of pending sends
} SendQueue;

// Function declarations
void create_mpi_particle_type();
void init_queue(SendQueue* queue);
void enqueue_send(SendQueue* queue, MPI_Request request, Particle* buffer);
void process_completed_sends(SendQueue* queue);
void read_input();
double get_random_double(double a, double b);
FILE* create_output_file();
void write_particles_to_csv(FILE* file, Particle* particles, double time);
Particle* initialize_local_particles(int world_rank, int world_size, int *localM);
void get_vortex_field(int i, int j, double *u, double *v);
void evolve_particles(Particle* particles, int localM);

int main(int argc, char** argv) {
    double start_time, end_time;
    MPI_Init(&argc, &argv);

    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    if (world_size < 2 && world_rank == 0) {
        fprintf(stderr, "Error: Need at least 2 MPI processes (1 writer + 1 worker).\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    srand(time(NULL) * world_rank);
    read_input();
    if (world_rank == 0) {
        start_time = MPI_Wtime();
    }

    // Particle distribution
    int localM;
    Particle* local_particles = NULL;
    if (world_rank != 0) {
        local_particles = initialize_local_particles(world_rank, world_size, &localM);
        if (!local_particles) {
            fprintf(stderr, "Rand %d: Failed to initialize local particles.\n", world_rank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        printf("Rank %d: Initialized %d local particles.\n", world_rank, localM);
    }

    // MPI Custom Datatype Creation
    create_mpi_particle_type();

    // Set up for rank 0 (Writer process)
    FILE* outputfile;
    Particle* all_particles = NULL;

    MPI_Request* recv_requests = NULL;
    Particle** recv_buffers = NULL;
    int* worker_local_M = NULL;

    if (world_rank == 0) {
        outputfile = create_output_file();

        all_particles = (Particle*)malloc(sizeof(Particle) * M);
        if (!all_particles) {
            perror("Rank 0: Failed to allocate buffer for all particles");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        // Allocating arrays for non-blocking receives from workers
        recv_requests = (MPI_Request*)malloc(sizeof(MPI_Request) * (world_size - 1));
        recv_buffers = (Particle**)malloc(sizeof(Particle*) * (world_size - 1));
        worker_local_M = (int*)malloc(sizeof(int) * (world_size - 1));
        if (!recv_requests || !recv_buffers || !worker_local_M) {
            perror("Rank 0: Failed to allocate receive arrays");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        int d = 0;
        for (int i=1; i<world_size; i++) {
            int worker_rank = i;
            int particles_this_worker = (int)(M / (world_size - 1));
            if (worker_rank == world_size - 1) {
                particles_this_worker += (M % (world_size - 1));
            }
            worker_local_M[i-1] = particles_this_worker;
            recv_buffers[i-1] = all_particles + d;
            d += particles_this_worker;
        }
    }

    // Setup for Worker Processes (Non-blocking Sends)
    SendQueue outstanding_sends;
    if (world_rank != 0) {
        init_queue(&outstanding_sends);
    }

    for (int t=1; t<=STEPS; t++) {
        double timestamp = t * DT;

        if (world_rank != 0) {
            evolve_particles(local_particles, localM);
            Particle* current_timestep_data = (Particle*)malloc(sizeof(Particle) * localM);
            if (!current_timestep_data) {
                printf("Rank %d: Failed to allocate timestep data buffer for timestep %d\n", world_rank, t);
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }

            memcpy(current_timestep_data, local_particles, localM * sizeof(Particle));

            // Initiate non-blocking send to rank 0
            MPI_Request send_req;
            int message_tag = t; // using timestep as tag
            MPI_Isend(current_timestep_data, localM, mpi_particle_type, 0, message_tag, MPI_COMM_WORLD, &send_req);
            enqueue_send(&outstanding_sends, send_req, current_timestep_data);
            process_completed_sends(&outstanding_sends);
        } else {
            int message_tag = t;
            for (int i=0; i<world_size-1; i++) {
                int worker_rank = i + 1;
                MPI_Irecv(recv_buffers[i], worker_local_M[i], mpi_particle_type, worker_rank, message_tag, MPI_COMM_WORLD, &recv_requests[i]);
            }

            MPI_Waitall(world_size - 1, recv_requests, MPI_STATUS_IGNORE);
            write_particles_to_csv(outputfile, all_particles, timestamp);
        }
    }

    if (world_rank != 0) {
        while(outstanding_sends.head != NULL) {
            process_completed_sends(&outstanding_sends);
            if (outstanding_sends.head != NULL) {
                MPI_Wait(&outstanding_sends.head->request, MPI_STATUS_IGNORE);
                process_completed_sends(&outstanding_sends);
            }
        }
    }

    if (world_rank == 0) {
        if (outputfile) {
            fclose(outputfile);
        }
        free(all_particles);
        free(recv_requests);
        free(recv_buffers);
        free(worker_local_M);
    }

    if (world_rank != 0) {
        if (local_particles) {
            free(local_particles);
        }
    }

    MPI_Type_free(&mpi_particle_type);
    if (world_rank == 0) {
        end_time = MPI_Wtime();
        printf("Total simulation time: %f seconds\n", end_time - start_time);
    }    

    MPI_Finalize();

    if (world_rank == 0) {
        printf("Parallel program completed. Particle positions stored in particle_data_parallel.csv");
    }
    return 0;
}

void create_mpi_particle_type() {
    const int num_members = 4;
    int lengths[4] = {1, 1, 1, 1};
    MPI_Datatype types[4] = {MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE};
    MPI_Aint offsets[4];

    offsets[0] = offsetof(Particle, x);
    offsets[1] = offsetof(Particle, y);
    offsets[2] = offsetof(Particle, up_x);
    offsets[3] = offsetof(Particle, vp_y);

    MPI_Type_create_struct(num_members, lengths, offsets, types, &mpi_particle_type);
    MPI_Type_commit(&mpi_particle_type);
}

void init_queue(SendQueue* queue) {
    queue->head = NULL;
    queue->tail = NULL;
    queue->count = 0;
}

void enqueue_send(SendQueue* queue, MPI_Request request, Particle* buffer) {
    SendNode* newNode = (SendNode*)malloc(sizeof(SendNode));
    if (!newNode) {
        perror("Failed to allocate SendNode");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    newNode->request = request;
    newNode->data_buffer = buffer;
    newNode->next = NULL;

    if (queue->tail == NULL) {
        queue->head = newNode;
        queue->tail = newNode;
    } else {
        queue->tail->next = newNode;
        queue->tail = newNode;
    }
    queue->count++;
}

void process_completed_sends(SendQueue* queue) {
    SendNode* current = queue->head;
    SendNode* prev = NULL;

    while(current != NULL) {
        int completed;
        MPI_Test(&current->request, &completed, MPI_STATUS_IGNORE);

        if (completed) {
            free(current->data_buffer);
            SendNode* to_free = current;

            if (prev == NULL) {
                queue->head = current->next;
            } else {
                prev->next = current->next;
            }

            if (queue->tail == to_free) {
                queue->tail = prev;
            }

            current = current->next;
            free(to_free);
            queue->count--;
        } else {
            break;
        }
    }

    if (queue->head == NULL) {
        queue->tail = NULL;
    }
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

    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    if (world_rank == 0) {
        printf("Read input parameters\nL = %f, DX = %f, M = %d, STEPS = %d, DT = %f\n", L, DX, M, STEPS, DT);
    }
}

double get_random_double(double a, double b) {
    double random = (double)rand() / RAND_MAX;
    return a + (b - a) * random;
}

FILE* create_output_file() {
    FILE* file = fopen("particle_data_parallel.csv", "w");
    if (file == NULL) {
        perror("Rank 0: Error opening CSV file for writing.");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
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
    fflush(file);
}

Particle* initialize_local_particles(int world_rank, int world_size, int *localM) {
    int n = world_size - 1;
    *localM = (int)(M / n);
    if (world_rank == world_size - 1) {
        *localM += (M % n);
    }

    Particle* particles = (Particle*)malloc(sizeof(Particle) * (*localM));
    if (!particles) return NULL;
    for (int i=0; i<(*localM); i++) {
        particles[i].x = get_random_double(0.0, (double)L);
        particles[i].y = get_random_double(0.0, (double)L);
        particles[i].up_x = get_random_double(-1.0, 1.0);
        particles[i].vp_y = get_random_double(-1.0, 1.0);
    }
    return particles;
}

void get_vortex_field(int i, int j, double *u, double *v) {
    double r_core = 0.4 * L;    // Core radius (set to 40% of domain size)
    double omega = 50.0;        //Angular velocity (rigid body rotation)
    double x_center = L / 2.0;  
    double y_center = L / 2.0;
    double gamma = 2.0 * PI * omega * r_core * r_core;

    double x = i * DX;
    double y = j * DX;
    double delta_x = x - x_center;
    double delta_y = y - y_center;
    double r = sqrt(delta_x * delta_x + delta_y * delta_y);

    if (r <= r_core) {
        // Rigid body rotation
        *u = -omega * delta_y;
        *v =  omega * delta_x;
    } else {
        if (r != 0) {
            *u = -(gamma / (2*PI)) * (delta_y / (r * r));
            *v =  (gamma / (2*PI)) * (delta_x / (r * r));                        
        } else {
            *u = 0.0;
            *v = 0.0;
        }
    }
    return;
}

void evolve_particles(Particle* particles, int localM) {
    // Parallelize this section using OpenMP
    #pragma omp parallel for schedule(dynamic)
    for (int p=0; p<localM; p++) {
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
            double u1, v1;
            get_vortex_field(i_left, j_bottom, &u1, &v1);
            u_interp = u1;
            v_interp = v1;
        } else if (i_left == i_right) {
            double u1, u2, v1, v2;
            get_vortex_field(i_left, j_bottom, &u1, &v1);
            get_vortex_field(i_left, j_top, &u2, &v2);
            u_interp = (1.0 - ty) * u1 + ty * u2;
            v_interp = (1.0 - ty) * v1 + ty * v2;
        } else if (j_bottom == j_top) {
            double u1, u2, v1, v2; 
            get_vortex_field(i_left, j_bottom, &u1, &v1);
            get_vortex_field(i_right, j_bottom, &u2, &v2);
            u_interp = (1.0 - tx) * u1 + tx * u2;
            v_interp = (1.0 - tx) * v1 + tx * v2;
        } else {
            double u1, u2, u3, u4, v1, v2, v3, v4;
            get_vortex_field(i_left, j_bottom, &u1, &v1);
            get_vortex_field(i_right, j_bottom, &u2, &v2);
            get_vortex_field(i_left, j_top, &u3, &v3);
            get_vortex_field(i_right, j_top, &u4, &v4);
            u_interp = (1.0 - tx) * (1.0 - ty) * u1 + 
                       tx * (1.0 - ty) * u2 + 
                       (1.0 - tx) * ty * u3 + 
                       tx * ty * u4;
            v_interp = (1.0 - tx) * (1.0 - ty) * v1 +
                       tx * (1.0 - ty) * v2 + 
                       (1.0 - tx) * ty * v3 + 
                       tx * ty * v4;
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
}

