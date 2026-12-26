# Examples that run on the CPU: limbox is plain C++17 there, no CUDA needed.
add_executable(limbox_lorenz lorenz.cpp)
target_link_libraries(limbox_lorenz PRIVATE limbox::limbox)

add_executable(limbox_pitfalls pitfalls.cpp)
target_link_libraries(limbox_pitfalls PRIVATE limbox::limbox)
