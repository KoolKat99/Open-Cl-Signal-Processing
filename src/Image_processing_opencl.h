#ifndef IMAGE_PROCESSING_OPENCL_H
#define IMAGE_PROCESSING_OPENCL_H

#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>
#define _USE_MATH_DEFINES
#include <math.h>
#include <CL/cl.h>
#include <CL/opencl.hpp>
#include <opencv2/opencv.hpp>
#include <curl/curl.h>



const std::string source_directory = SOURCE_DIR;
constexpr float PI_F = 3.1415927f;


struct OpenCLContext {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program program;
};


OpenCLContext init_opencl(const std::string& source_path, bool use_cpu = false);
std::string read_cl_file(const std::string& file_name);
size_t WriteCallback(void* contents, size_t size, size_t nmemb, void* userp);
cv::Mat download_image(const std::string& url);
void concatonate_all_kernel_files();

//Functions using opencl
cv::Mat invert_image(OpenCLContext& clctx, cv::Mat image);






#endif