
# adding gtest
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        release-1.10.0
)
FetchContent_MakeAvailable(googletest)

# # Add test executable
# add_executable(MyTests bilinear_resizing_tests.cpp ../src/main.cpp)

# # Link GoogleTest and the code under test
# target_link_libraries(MyTests
# PRIVATE
#   GTest::gtest_main
#   my_project_library  # <-- the target from src/CMakeLists.txt
# )

# # Enable test discovery
# include(GoogleTest)
# gtest_discover_tests(MyTests)