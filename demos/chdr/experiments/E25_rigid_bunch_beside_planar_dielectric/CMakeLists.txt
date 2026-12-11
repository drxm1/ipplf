add_executable(chdr-experiment-e25 run_experiment.cpp)
target_link_libraries(chdr-experiment-e25 PRIVATE chdr-application chdr-diagnostics)

if(BUILD_TESTING)
  add_executable(test-e25-checks test_checks.cpp)
  target_link_libraries(test-e25-checks PRIVATE chdr-application chdr-diagnostics)
  target_compile_definitions(test-e25-checks
                             PRIVATE E25_INPUT_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/inputs")
  add_test(NAME chdr.experiments.e25.checks COMMAND test-e25-checks)
  set_tests_properties(
    chdr.experiments.e25.checks PROPERTIES LABELS "chdr;experiment;unit" ENVIRONMENT
                                           "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME chdr.experiments.e25.checks.mpi2
             COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test-e25-checks> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      chdr.experiments.e25.checks.mpi2
      PROPERTIES LABELS "chdr;experiment;unit;mpi" PROCESSORS 2 ENVIRONMENT
                 "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()
