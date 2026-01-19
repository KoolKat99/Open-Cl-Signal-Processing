#include <Image_processing_opencl.h>

// Tutorial from article "https://programmerclick.com/article/47811146604/"







OpenCLContext init_opencl(const std::string& source_path, bool use_cpu) {
    OpenCLContext clctx;

    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) {
        throw std::runtime_error("No OpenCL platforms found.");
    }

    //lets just force gpu for now
    //cl_device_type type = use_cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
    cl_device_type type = CL_DEVICE_TYPE_GPU;


    for (auto& platform : platforms) {
        std::vector<cl::Device> devices;
        platform.getDevices(type, &devices);
        if (!devices.empty()) {
            clctx.platform = platform;
            clctx.device = devices[0];
            break;
        }
    }


    // //Comment out to force gpu usage
    // if (!clctx.device()) {
    //     // Fallback to any device
    //     for (auto& platform : platforms) {
    //         std::vector<cl::Device> devices;
    //         platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
    //         if (!devices.empty()) {
    //             clctx.platform = platform;
    //             clctx.device = devices[0];
    //             break;
    //         }
    //     }
    // }


    if (!clctx.device()) {
        throw std::runtime_error("No OpenCL devices found.");
    }

    std::cout << "Using platform: " << clctx.platform.getInfo<CL_PLATFORM_NAME>() << "\n";
    std::cout << "Using device: "   << clctx.device.getInfo<CL_DEVICE_NAME>() << "\n";

    clctx.context = cl::Context({clctx.device});
    clctx.queue = cl::CommandQueue(clctx.context, clctx.device);

    std::string kernel_code = read_cl_file(source_path);
    cl::Program::Sources sources;
    sources.push_back({kernel_code.c_str(), kernel_code.length()});

    clctx.program = cl::Program(clctx.context, sources);
    if (clctx.program.build({clctx.device}) != CL_SUCCESS) {
        std::string build_log = clctx.program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(clctx.device);
        throw std::runtime_error("Error building kernel: " + build_log);
    }

    return clctx;
}



//Mat constructor doesn't do a deep copy

//requires cv:Mat to be uchar
cv::Mat invert_image(OpenCLContext& clctx, cv::Mat image) {
    //assuming image is grayscale then that would imply that we
    //int width = image.cols;
    //int height = image.rows;

    // TO DO: make it work with non grayscale images
    // if color then [B_0, G_0, R_0, B_1, G_1, R_1, ..., B_n, G_n, R_n]

    // flatten the image matrix
    int flattened_array_length = image.total()*image.channels();
    cv::Mat flattened_image = image.reshape(1, 1);
    // cv::Mat flattened_image = image.reshape(1, flattened_array_length);
    uchar* input_data = image.ptr<uchar>();


    //put it on the buffer
    cl_int err;
    cl::Buffer data_buffer(clctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(uchar)*flattened_array_length, (void*)input_data, &err);
    cl::Buffer output_buffer(clctx.context, CL_MEM_READ_WRITE, sizeof(uchar)*flattened_array_length);


    //set our parameter arguments
    cl::Kernel kernel(clctx.program, "invert_image");
    kernel.setArg(0, data_buffer);
    kernel.setArg(1, output_buffer);
    cl::NDRange global(flattened_array_length);
    

    //run our kernel
    clctx.queue.enqueueNDRangeKernel(kernel, cl::NullRange, global, cl::NullRange);
    std::cout << "Succesfully Run Kernel" << std::endl;

    
    //copy data from our kernel to our cpu
    cv::Mat flattened_inverted_image(1, flattened_array_length, CV_8UC1);
    clctx.queue.enqueueReadBuffer(output_buffer, CL_TRUE, 0, sizeof(uchar)*flattened_array_length, flattened_inverted_image.data);


    //turn data back into cv::Mat
    cv::Mat inverted_image = flattened_inverted_image.reshape(image.channels(), image.rows);

    

    return inverted_image;

}




std::string read_cl_file(const std::string& file_name) {
    std::ifstream file(file_name);

    if(!file.is_open()) {
        std::cerr << "error opening file named: " << file_name << std::endl;
    }

    std::ostringstream output_stream;
    output_stream << file.rdbuf();
    file.close();

    return output_stream.str();
}




// Callback for libcurl to write received data into a std::vector
size_t WriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t totalSize = size * nmemb;
    std::vector<uchar>* buffer = (std::vector<uchar>*)userp;
    uchar* data = (uchar*)contents;
    buffer->insert(buffer->end(), data, data + totalSize);
    return totalSize;
}


//I have no idea whats going on here, downloading an image from the web
cv::Mat download_image(const std::string& url) {
    CURL* curl = curl_easy_init();

    if (!curl) {
        std::cerr << "Failed to initialize curl\n";
        exit(1);
    }

    std::vector<uchar> imageBuffer;

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &imageBuffer);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);  // Follow redirects

    CURLcode res = curl_easy_perform(curl);
    if (res != CURLE_OK) {
        std::cerr << "curl_easy_perform() failed: " << curl_easy_strerror(res) << "\n";
        curl_easy_cleanup(curl);
        exit(1);
    }
    curl_easy_cleanup(curl);

    // Decode the image from the memory buffer into cv::Mat
    cv::Mat img = cv::imdecode(imageBuffer, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to decode image\n";
        exit(1);
    }

    return img;
}







//takes everything in directory src/kernel_files and concatonates it into kernel.cl
void concatonate_all_kernel_files() {

}















