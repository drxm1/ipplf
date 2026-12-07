include(AddIpplTest)
add_ippl_test(test-chdr-source COMPILE_ONLY SOURCES test_rigid_charge.cpp)
target_link_libraries(test-chdr-source PRIVATE chdr-core chdr-diagnostics chdr-testing)
target_compile_options(test-chdr-source PRIVATE -UNDEBUG)
add_test(NAME chdr.source.unit.serial COMMAND test-chdr-source)
set_tests_properties(
  chdr.source.unit.serial PROPERTIES TIMEOUT 60 LABELS "chdr;source;unit" ENVIRONMENT
                                     "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(MPIEXEC_EXECUTABLE)
  add_test(NAME chdr.source.unit.mpi2
           COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:test-chdr-source> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(
    chdr.source.unit.mpi2
    PROPERTIES TIMEOUT
               60
               PROCESSORS
               2
               LABELS
               "chdr;source;unit;mpi"
               ENVIRONMENT
               "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
