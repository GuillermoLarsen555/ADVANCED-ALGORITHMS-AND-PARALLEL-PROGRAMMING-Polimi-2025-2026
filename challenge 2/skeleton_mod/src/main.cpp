#include "data.hpp"
#include "process.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <mpi.h>
#include <sstream>
#include <vector>

extern "C" {
#include "mpi_error_check.h"
}

int main(int argc, char* argv[]) {
  // initialize the MPI environment
  int provided_thread_level;
  const int rc_init = MPI_Init_thread(&argc, &argv, MPI_THREAD_SINGLE, &provided_thread_level);
  exit_on_fail(rc_init);
  if (provided_thread_level < MPI_THREAD_SINGLE) {
    std::cerr << "Minimum MPI level not satisfied ..." << std::endl;
    std::cerr << "Out of curiosity, which implementation are you using?" << std::endl;
    return EXIT_FAILURE;
  }
  
  //==---------------------------------------------------------------------------------------------------==//
  // information about this run
  //==---------------------------------------------------------------------------------------------------==//
  // rank information
  int world_rank    = 0;
  const int rc_rank = MPI_Comm_rank(MPI_COMM_WORLD, &world_rank); // i need the address of this process
  exit_on_fail(rc_rank);
  // world size information
  int world_size = 0;
  const int rc_size = MPI_Comm_size(MPI_COMM_WORLD, &world_size); // i need to know how many processes are there
  exit_on_fail(rc_size);
  // make sure to have at least two processes
  if (world_size < 2) {
    printf("Unable to play alone :(\n");
    return EXIT_FAILURE;
  }
  //==---------------------------------------------------------------------------------------------------==//
  // DATA GENERATION PHASE
  //==---------------------------------------------------------------------------------------------------==//
  // This phase aim at generating the dataset to compute. It mimicks the operation of reading molecules from
  // a file and parse them. Leave this section as it is, at the end the process that happen to have rank 0
  // will have all the initialized data.
  // Please, note that the number of molecules comes from a command line argument, so it is known at runtime
  // but YOU CAN ASSUME THAT THEY ARE A MULTIPLE OF THE NUMBER PROCESSSES(WORLD SIZE)

  // not change
  // generate data only on rank 0
  auto data = std::vector<chem::molecule>{};
  if (world_rank == 0) {
    if (argc < 2) {
      std::cerr << "Error: illegal parameter number!" << std::endl;
      std::cout << "Usage:" << std::endl;
      std::cout << "\t" << argv[0] << " num_data" << std::endl;
      return EXIT_FAILURE;
    }
    auto parser   = std::istringstream(argv[1]);
    auto num_data = std::uint32_t{0};
    parser >> num_data;
    if (parser.fail()) {
      std::cerr << "Error: unable to understand the number \"" << argv[1] << '"' << std::endl;
      return EXIT_FAILURE;
    }
    data = chem::generate_data(num_data); // all the molecule generated are here
  }

  //==---------------------------------------------------------------------------------------------------==//
  // COMPUTATION PHASE
  //==---------------------------------------------------------------------------------------------------==//
  // You should distribute the computation across all the processes that the user launched. In this skeleton
  // application the rank 0 has all the data and computes all the data. You can use this code to generate the
  // reference data and check if they remain the same while changing the number of processes
      //==---------------------------------------------------------------------------------------------------==//
    // PREPARATION TO COMPUTE PHASE
    //==---------------------------------------------------------------------------------------------------==//
    int total_molecules = 0;
    int local_molecules = 0;
    // the other processes need to know how many molecules need to compute
    if(world_rank == 0) {
      total_molecules = static_cast<int>(data.size());
      printf("MPI %i: there are %i molecules to process\n", world_rank, total_molecules);
      local_molecules = total_molecules / world_size;
      printf("MPI %i: each process will compute %i molecules\n", world_rank, local_molecules);
    }
    MPI_Bcast(&local_molecules, 1, MPI_INT, 0, MPI_COMM_WORLD); // doing the syncronization
    if (world_rank > 0){
      printf("MPI %i: recive the information\n", world_rank);
    }

    // create the molecule MPI datatype
    MPI_Datatype molecule_type = chem::create_molecule_MPI_type();
    std::vector<chem::molecule> local_data(local_molecules);
    // distribute the data to all the processes
    const int RC_scatter = MPI_Scatter((world_rank == 0 ? data.data() : nullptr),// only rank 0 has the data to send
                local_molecules, molecule_type,
                local_data.data(), local_molecules, molecule_type,
                0, MPI_COMM_WORLD);
    exit_on_fail(RC_scatter);
    printf("MPI %i: recived its molecules\n", world_rank);
    //==---------------------------------------------------------------------------------------------------==//
    // COMPUTATION 
    //==---------------------------------------------------------------------------------------------------==//
    // each process compute its own molecules
    for (auto& molecule: local_data) { 
      chem::score(molecule); 
    } // compute local molecules
    printf("MPI %i: compute its molecules\n", world_rank);
    // at this point each process has computed its own molecules and stored in local_data


  //==---------------------------------------------------------------------------------------------------==//
  // REDUCTION PHASE
  //==---------------------------------------------------------------------------------------------------==//
  // Each process should have the scores of an input subset. The goal of this phase is to perform a reduction
  // and collect in one process the global optimal 1% of molecules. In this skeleton application is trivial
  // since the process with rank 0 has already all the data.
// i want the top 1% of molecules

    //==---------------------------------------------------------------------------------------------------==//
    // LOCAL SELECTION PHASE
    //==---------------------------------------------------------------------------------------------------==//

    // each process search the 1% of its molecules
    std::sort(local_data.begin(), local_data.end()); // lower indexes better molecules

    const auto local_num_output =
        std::max(static_cast<std::size_t>(static_cast<float>(local_data.size()) * 0.01), std::size_t{1});
    local_data.resize(local_num_output);
    printf("MPI %i: selected its best molecules\n", world_rank);

    // storage for the local best molecules
    std::vector<chem::molecule> local_best(
      local_data.begin(),
      local_data.end()
    );
    int current_size = static_cast<int>(local_best.size());


    //==---------------------------------------------------------------------------------------------------==//
    // GLOBAL SELECTION PHASE
    //==---------------------------------------------------------------------------------------------------==//
    // our 1% molecules 
    const int K_global = std::max(1, static_cast<int>(static_cast<double>(total_molecules) * 0.01));
    int step = 1;
    while (step < world_size) {
      if (world_rank % (2 * step) == 0) {// recive
        int partner = world_rank + step;
        if (partner < world_size) { // check if the partner exists
          int recv_size = 0;
          MPI_Status status;
          exit_on_fail(MPI_Recv(&recv_size, 1, MPI_INT, partner, 0,
                                MPI_COMM_WORLD, &status));

          std::vector<chem::molecule> recv_buf(recv_size);
          if (recv_size > 0) {
            int recv = MPI_Recv(recv_buf.data(), recv_size, molecule_type,
                                  partner, 1, MPI_COMM_WORLD, &status);
            exit_on_fail(recv);
          }

          // Merge sort of 2 lists
          std::vector<chem::molecule> merged;
          merged.reserve(current_size + recv_size);

          std::merge(local_best.begin(), local_best.begin() + current_size,
                    recv_buf.begin(), recv_buf.end(),
                    std::back_inserter(merged));

          // remain only the top K_global
          if (static_cast<int>(merged.size()) > K_global) {
            merged.resize(K_global);
          }

          local_best.swap(merged); // now local_best contains the merged data
          current_size = static_cast<int>(local_best.size());

          std::printf("MPI %d: merged with %d, now has %d candidates\n",
                      world_rank, partner, current_size);
        }
      } else {
        // SEND
        int partner = world_rank - step;

        int mpisend = MPI_Send(&current_size, 1, MPI_INT, partner, 0, MPI_COMM_WORLD);
        exit_on_fail(mpisend);

        if (current_size > 0) {
          int mpisend = MPI_Send(local_best.data(), current_size, molecule_type,
                                partner, 1, MPI_COMM_WORLD);
          exit_on_fail(mpisend);
        }

        std::printf("MPI %d: sent %d candidates to %d and exits reduction\n",
                    world_rank, current_size, partner);
        break; // the process can exit the reduction
      }

      step *= 2;
    }

  //==---------------------------------------------------------------------------------------------------==//
  // OUTPUT PHASE
  //==---------------------------------------------------------------------------------------------------==//
  // The process with the output must call this function to display the data. The validator will use those
  // lines to check whether the application provides the correct answer.
  if (world_rank == 0){
    data = std::move(local_best);
    print_data(data);
  }
  

  // clear the MPI environment
  const int rc_type_free = MPI_Type_free(&molecule_type);
  exit_on_fail(rc_type_free);
  const int rc_finalize = MPI_Finalize();
  exit_on_fail(rc_finalize);


  // if we reach this point, everything is fine
  return EXIT_SUCCESS;
}
