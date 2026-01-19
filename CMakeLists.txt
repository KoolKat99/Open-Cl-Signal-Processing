cmake_minimum_required(VERSION 3.10)

# HOW TO DEBUG WITH CMAKE (https://www.youtube.com/watch?v=Rfj40xW9q6w&list=WL&index=2&t=304s)

# Project name and version
set(PROJECT_NAME "My_Project")
project(${PROJECT_NAME} VERSION 1.0)

# Set the C standard
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED True)
set(CMAKE_CXX_STANDARD 17)          # Set the C++ standard (14, 17, 20, etc.)
set(CMAKE_CXX_STANDARD_REQUIRED True)


set(SRC_DIR "${CMAKE_SOURCE_DIR}/src")
set(IMAGE_RESULT_DIRECTORY "${CMAKE_SOURCE_DIR}/image_results/")
set(IMAGE_DIRECTORY "${CMAKE_SOURCE_DIR}/images/")


# Include source directory
include_directories(${SRC_DIR})

# Get all .c files in src/
file(GLOB SOURCES "${SRC_DIR}/*.cpp")

# # Debugging cmake
# message("Looking for files...")
# foreach(file ${SOURCES})
#     message(STATUS "Found source file: ${file}")
# endforeach()


# adding python
find_package(Python3 REQUIRED COMPONENTS Interpreter)


# adding CURL
find_package(CURL REQUIRED)

# adding opencv image processsing library
# if needed we can use this as reference "https://stackoverflow.com/questions/64156798/including-opencv-with-fetchcontent-does-not-work"
# im using opencv4 4.5.4
find_package(OpenCV 4.5.4 EXACT REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# adding opencl gpu acceleratio library
set(OPENCL_VERSION 300)

find_package(OpenCL REQUIRED)
# find_package(OpenCL 1.2 EXACT REQUIRED)

# Create the executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Adding libraries to executable
target_link_libraries(${PROJECT_NAME} PRIVATE CURL::libcurl OpenCL::OpenCL ${OpenCV_LIBS})


# Passing variables to program
target_compile_definitions(${PROJECT_NAME} PRIVATE 
    IMAGE_DIRECTORY="${IMAGE_DIRECTORY}" 
    SOURCE_DIR="${SRC_DIR}" 
    IMAGE_RESULT_DIRECTORY="${IMAGE_RESULT_DIRECTORY}"
    CL_HPP_TARGET_OPENCL_VERSION=${OPENCL_VERSION}   
    CL_TARGET_OPENCL_VERSION=${OPENCL_VERSION}
)




# #hopefully it auto understands to check tests directory
# enable_testing()
# add_subdirectory(tests)






