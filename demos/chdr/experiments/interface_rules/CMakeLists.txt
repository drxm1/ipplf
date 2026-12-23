add_executable(chdr-interface-compare EXCLUDE_FROM_ALL Compare.cpp)
target_link_libraries(chdr-interface-compare PRIVATE chdr-core nlohmann_json::nlohmann_json)

add_executable(chdr-two-color EXCLUDE_FROM_ALL Batch.cpp HaloMeasurements.cpp)
target_link_libraries(chdr-two-color PRIVATE chdr-core nlohmann_json::nlohmann_json)
