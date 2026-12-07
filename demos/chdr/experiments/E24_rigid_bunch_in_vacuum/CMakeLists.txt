add_executable(chdr-experiment-e24 run_experiment.cpp)
target_link_libraries(chdr-experiment-e24 PRIVATE chdr-application chdr-diagnostics)

if(BUILD_TESTING)
  add_executable(test-e24-reference test_reference.cpp)
  target_link_libraries(test-e24-reference PRIVATE chdr-application chdr-diagnostics)
  add_test(NAME chdr.experiments.e24.reference COMMAND test-e24-reference)
  set_tests_properties(
    chdr.experiments.e24.reference PROPERTIES LABELS "chdr;experiment;unit" ENVIRONMENT
                                              "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME chdr.experiments.e24.reference.mpi2
             COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test-e24-reference> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      chdr.experiments.e24.reference.mpi2
      PROPERTIES LABELS "chdr;experiment;unit;mpi" PROCESSORS 2 ENVIRONMENT
                 "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()
