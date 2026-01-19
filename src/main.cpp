#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <sstream>
#include <complex>
#include <Image_processing_opencl.h>
#include <opencv2/core/ocl.hpp>

// Tutorial from article "https://programmerclick.com/article/47811146604/"





void simple_add(OpenCLContext& clctx, const int* A, const int* B, int* C, int size);
cv::Mat invert_image_without_opencl(cv::Mat image);
cv::Mat lanczos_resizing_fourier_without_opencl(cv::Mat image, int new_width, int new_height);
void lanczos_resizing_fourier_helper(cv::Mat image, int new_width, int new_height);



//cant use cpu with radeon graphics for some reason
int main(int argc, char** argv) {
    //bool use_cpu = (argc > 1 && std::string(argv[1]) == "--cpu");

    if(argc > 1) {
        std::string file_name = argv[1];
        //cv::Mat image();
    }

    //check if opencv is using opencl
    if (cv::ocl::haveOpenCL()) {
        std::cout << "OpenCL is available.\n";
        cv::ocl::setUseOpenCL(true);
        std::cout << "OpenCL device: " << cv::ocl::Context::getDefault().device(0).name() << "\n";
        std::cout << "OpenCL version is: " << cv::ocl::Context::getDefault().device(0).version() << "\n";
    } else {
        std::cout << "OpenCL is not available.\n";
    }


    //LOAD IMAGE
    cv::Mat image_cpu = download_image("https://imgs.search.brave.com/LowPptm49zIE3Sfwg6yGDr2Rf7L8-iGo2e_sfUdQqnA/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9pLnNz/dGF0aWMubmV0LzRT/ZWJxLnBuZw");
    

    //lanczos_resizing_fourier_helper(image, image.cols*1.5, image.rows*1.5);

    cv::UMat image, resized_image;
    image_cpu.copyTo(image);


    {
        auto start = std::chrono::high_resolution_clock::now();

        resize(image, resized_image, cv::Size(image.cols*2.0, image.rows*2.0), 0, 0, cv::INTER_CUBIC);

        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        std::cout << "Elapsed time for gpu accelerated inversion: " << elapsed.count() << " seconds\n";

        cv::Mat display;
        resized_image.copyTo(display);  // Copy UMat back to Mat for imshow
        cv::imshow("Cubic resized Image", display);
        cv::waitKey(0);
    }

    {
        auto start = std::chrono::high_resolution_clock::now();

        resize(image, resized_image, cv::Size(image.cols*2.0, image.rows*2.0), 0, 0, cv::INTER_LINEAR);

        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        std::cout << "Elapsed time for gpu accelerated inversion: " << elapsed.count() << " seconds\n";

        cv::Mat display;
        resized_image.copyTo(display);  // Copy UMat back to Mat for imshow
        cv::imshow("Linear resized Image", display);
        cv::waitKey(0);
    }


    {
        auto start = std::chrono::high_resolution_clock::now();

        resize(image, resized_image, cv::Size(image.cols*2.0, image.rows*2.0), 0, 0, cv::INTER_LANCZOS4);

        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        std::cout << "Elapsed time for gpu accelerated inversion: " << elapsed.count() << " seconds\n";

        cv::Mat display;
        resized_image.copyTo(display);  // Copy UMat back to Mat for imshow
        cv::imshow("Lanczos resized Image", display);
        cv::waitKey(0);

    }
    


    // //LOAD ALL OPENCL FUNCTIONS
    // try {

    //     std::cout << source_directory << "/kernel_files/invert_image.cl" << std::endl;

    //     OpenCLContext clctx = init_opencl(source_directory + "/kernel_files/invert_image.cl");
    //     //OpenCLContext clctx = init_opencl(source_directory + "/kernel_files/kernel.cl", use_cpu);


    //     auto start = std::chrono::high_resolution_clock::now();

    //     cv::Mat inverted_image = invert_image(clctx, image);

    //     auto end = std::chrono::high_resolution_clock::now();
    //     std::chrono::duration<double> elapsed = end - start;

    //     std::cout << "Elapsed time for gpu accelerated inversion: " << elapsed.count() << " seconds\n";


    //     cv::imshow("Inverted Image", inverted_image);
    //     cv::waitKey(0);
        

    // } catch (const std::exception& e) {
    //     std::cerr << "OpenCL error: " << e.what() << "\n";
    //     return 1;
    // }

    // {
    //     auto start = std::chrono::high_resolution_clock::now();

    //     cv::Mat inverted_image = invert_image_without_opencl(image);

    //     auto end = std::chrono::high_resolution_clock::now();
    //     std::chrono::duration<double> elapsed = end - start;

    //     std::cout << "Elapsed time for base version: " << elapsed.count() << " seconds\n";

    //     cv::imshow("Inverted Image", inverted_image);
    //     cv::waitKey(0);
    // }

    return 0;
}








//discrete fourier transform on images
cv::Mat DFT2D_without_opencl(cv::Mat image) {
    //goal is to do DFT on all the rows then from this output do DFT on columns

    //ensure that image is a float
    if (image.depth() == CV_32F) {
        std::cout << "Matrix is of type float (CV_32F)" << std::endl;
    }else {
        std::cerr << "Matrix is not of type float (CV_32F)" << std::endl;
        exit(1);
    }
    int width = image.cols;
    int height = image.rows;

    //change this to use colored images in the future
    cv::Mat temp(height, width, CV_32FC2);
    cv::Mat output(height, width, CV_32FC2);

    for(int i = 0; i < height; ++i) {
        for(int j = 0; j < width; ++j) {
            float re_sum = 0.0f;
            float im_sum = 0.0f;
            float pixel = image.at<float>(i,j);
            for(int n = 0; n < width; ++n) {
                float angle = -2.0f * PI_F * ((j * n)/width);
                re_sum += pixel * std::cos(angle);
                im_sum += pixel * std::sin(angle);
            }
            temp.at<cv::Vec2f>(i,j) = cv::Vec2f(re_sum, im_sum);
        }
    }


    for(int j = 0; j < width; ++j) {
        for(int i = 0; i < height; ++j) {
            float re_sum = 0.0f;
            float im_sum = 0.0f;
            cv::Vec2f& val = temp.at<cv::Vec2f>(i,j);
            for(int n = 0; n < height; ++n) {
                float angle = -2.0f * PI_F * ((i * n)/height);
                re_sum += val[0] * std::cos(angle);
                im_sum += val[1] * std::sin(angle);
            }
            output.at<cv::Vec2f>(i,j) = cv::Vec2f(re_sum, im_sum);
        }
    }
    return output;

}



// cv::Mat DFT2D(OpenCLContext& clctx, cv::Mat image) {
//     //TO DO:
//     //ensure it works for n dimensional matrix
    
// }





/*
Q11 ------ Q21
 |           |
 |   P(x,y)  |
 |           |
Q12 ------ Q22

our goal is to interpolate for the value of P so first its
necessary to find the slop between point Q11 and Q21, and points Q12 and Q22 ->
the slope between them is simply k_1 = (Q21 - Q11) and k_2 = (Q12 - Q22) ->
then P_s1(x) = k_1*x + Q11 and P_s2(x) = k_2*x + Q12. 
So then P = (P_s2(x) - P_s1(x))*y + P_s2(x)
*/

// //we can optimize by computing everything within a certain box together
// cv::Mat bilinear_resizing(OpenCLContext& clctx, cv::Mat old_image, int new_width, int new_height) {
//     //we calculate dx values here to optimize
//     int old_width = old_image.cols;
//     int old_height = old_image.rows;

//     //step sizes in source image
//     double width_stepsize = (static_cast<double>(old_width) - 1.0) / (static_cast<double>(new_width) - 1.0);
//     double height_stepsize = (static_cast<double>(old_height) - 1.0) / (static_cast<double>(new_height) - 1.0);


//     //if these values are big then we can group up a bunch of numbers and throw into opencl
//     int optimized_x_values = std::floor(1.0/width_stepsize);
//     int optimized_y_values = std::floor(1.0/height_stepsize);


//     //we can check if its better to do x or y optimzation with the following
//     bool x_or_y_optimization = optimized_x_values <= optimized_y_values;



    

//     cv::Mat resizing_matrix; 

//     if(x_or_y_optimization) {
//         //x optimization
//         resizing_matrix = cv::Mat::zeros(new_height, old_width, CV_MAKETYPE(old_image.depth, optimized_x_values + 1));

//         for (int i = 0; i < new_height; ++i) {
//             float* row_ptr = resizing_matrix.ptr<float>(i);

//             for (int j = 0; j < old_width; ++j) {
//                 int old_x = static_cast<int>(std::floor(static_cast<double>(j) * width_stepsize));
//                 float value = static_cast<float>(j * width_stepsize - old_x);

//                 // This stores `value` in the first channel (c = 0) for (i, j)
//                 // You can change `c` to whatever channel you want to write to
//                 int c = 0;

//                 row_ptr[j * optimized_x_values + c] += value;
//             }
//         }


//     }else {
//         //y optimization
//         resizing_matrix = cv::Mat::zeros(old_height, new_width, CV_MAKETYPE(old_image.type(), optimized_y_values + 1));

//         for(int j = 0; j < new_width; ++j) {
//             for(int i = 0; i < new_height; ++i) {

//             }
//         }

//     }





//     //implies theres no performance boost to doing our optimization, these values also have to be less than 16
//     if(optimized_x_values < 2 && optimized_y_values < 2) {
//         //do normal bilinear_resizing
//         //send 4 points and our pixel pos to find value

//     }else if(optimized_x_values < 3 && optimized_y_values < 3) {
        

//     }else if(optimized_x_values < 4 && optimized_y_values < 4) {

//     }else if(optimized_x_values < 8 && optimized_y_values < 8) {

//     }else if(optimized_x_values < 16 && optimized_y_values < 16) {

//     }else if(optimized_x_values == 16 && optimized_y_values == 16){

//     }else {
//         //have to seperate it into different functions somehow
//     }

//     //adding doubles can lead to round offs that result in bugs when we floor our values

// }




cv::Mat lanczos_resizing_fourier_without_opencl(cv::Mat image, int new_width, int new_height) {


    cv::Mat float_img;
    image.convertTo(float_img, CV_32F);

    cv::Mat planes[] = { float_img, cv::Mat::zeros(float_img.size(), CV_32F) };
    cv::Mat complex_input;
    cv::merge(planes, 2, complex_input); // Now CV_32FC2

    cv::Mat dft_result;
    cv::dft(complex_input, dft_result); // Same result, but more explicit

    cv::Mat dft_planes[2];
    cv::split(dft_result, dft_planes);

    //now we do bilinear resizing on dftResult
    cv::Mat resized_dft_re;
    cv::resize(dft_planes[0], resized_dft_re, cv::Size(new_width, new_height), 0, 0, cv::INTER_LINEAR_EXACT);

    cv::Mat resized_dft_im;
    cv::resize(dft_planes[1], resized_dft_im, cv::Size(new_width, new_height), 0, 0, cv::INTER_LINEAR_EXACT);

    cv::Mat resized_dft;
    cv::merge(std::vector<cv::Mat>{resized_dft_re, resized_dft_im}, resized_dft);

    //now inverse fourier transform
    cv::Mat float_resized_image;
    cv::idft(resized_dft, float_resized_image, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);

    //turn back into uchar
    cv::Mat resized_image;
    float_resized_image.convertTo(resized_image, CV_8U);

    return resized_image;
}




void lanczos_resizing_fourier_helper(cv::Mat image, int new_width, int new_height) {
    //image seperated by colors
    std::vector<cv::Mat> channels;
    cv::split(image, channels);

    cv::Mat resized_blue_image = lanczos_resizing_fourier_without_opencl(channels[0], new_width, new_height);
    cv::Mat resized_green_image = lanczos_resizing_fourier_without_opencl(channels[1], new_width, new_height);
    cv::Mat resized_red_image = lanczos_resizing_fourier_without_opencl(channels[2], new_width, new_height);

    std::vector<cv::Mat> merged_channels = {resized_blue_image, resized_green_image, resized_red_image};

    cv::Mat resized_image;
    cv::merge(merged_channels, resized_image);

    cv::imshow("Resized Image", resized_image);
    cv::waitKey(0);
}



void simple_add(OpenCLContext& clctx, const int* A, const int* B, int* C, int size) {
    cl::Buffer buffer_A(clctx.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int)*size, (void*)A);
    cl::Buffer buffer_B(clctx.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int)*size, (void*)B);
    cl::Buffer buffer_C(clctx.context, CL_MEM_READ_WRITE, sizeof(int)*size);

    cl::Kernel kernel(clctx.program, "simple_add");
    kernel.setArg(0, buffer_A);
    kernel.setArg(1, buffer_B);
    kernel.setArg(2, buffer_C);

    cl::NDRange global(size);
    clctx.queue.enqueueNDRangeKernel(kernel, cl::NullRange, global, cl::NullRange);
    clctx.queue.enqueueReadBuffer(buffer_C, CL_TRUE, 0, sizeof(int)*size, C);
}




void convolution(OpenCLContext& clctx, cv::Mat old_image, cv::Mat new_image, cv::Mat kernel) {
    //with von neumann boundaries 
}


//This produces a 2d kernel of the sinc function
//usually best to ensure that size is odd
//its best to make the sample_rate >= 2*period by shannon nyquist theorem
//kernel is calculated with sinc(pi*dist)*sinc(period*pi*distance)
cv::Mat create_sinc_matrix_without_opencl(double period, double sample_rate, int size) {
    cv::Mat output(size, size, CV_32FC1);
    double center = static_cast<double>(size-1)/(2.0);
    for(int i = 0; i < size; ++i) {
        double dy_squared = ((i-center)*(i-center))/(sample_rate*sample_rate);
        double extra = PI_F*PI_F*period;
        for(int j = 0; j < size; ++j) {
            double dx = (j-center)/sample_rate;
            double distance = std::sqrt(dy_squared + dx*dx);
            if(distance != 0.0) {
                output.at<float>(i,j) = static_cast<float>(std::sin(distance*PI_F)*std::sin(distance*period*PI_F))/(distance*distance*extra);
            }else {
                output.at<float>(i,j) = 1.0f;
            }
            
        }
    }
    return output;
}


//Produces a 2d kernel of a gaussian
//spread is measured by the std_dev
//sample rate is set at 1, so choose std_dev to correlate with this
cv::Mat create_gaussian_kernel_without_opencl(double std_dev, int size) {
    cv::Mat output(size, size, CV_64FC1);
    double center = static_cast<double>(size-1)/(2.0);
    double denom = (2*std_dev*std_dev);
    for(int i = 0; i < size; ++i) {
        double dy_squared = (i - center)*(i - center);
        for(int j = 0; j < size; ++j) {
            double dx_squared = (j - center)*(j - center);
            output.at<double>(i,j) = (exp(-(dx_squared + dy_squared)/denom))/(M_PI*denom);
        }
    }
    return output;
}



//KERNEL MUST BE ODD SIZE
template <typename T>
cv::Mat matrix_wrap_around_without_opencl(cv::Mat matrix, int new_width, int new_height) {
    int old_width = matrix.cols;
    int old_height = matrix.rows;
    //init a new matrix with zeroes
    cv::Mat output = Mat::zeros(new_width, new_height, matrix.type());
    //get half sizes;
    int half_old_width = old_width / 2;
    int half_old_height = old_height / 2;

    for (int y = 0; y < old_height; ++y) {
        for (int x = 0; x < old_width; ++x) {
            //wrapped destination coordinates
            int dst_x = (x - cx + new_width) % new_width;
            int dst_y = (y - cy + new_height) % new_height;
            output.at<T>(dst_y, dst_x) = kernel.at<T>(y, x);
        }
    }

    return output;
}



cv::Mat fast_fourier_transform_without_opencl(cv:Mat matrix) {
    //will return a same sized matrix with twice as many channels
    
}



//requires cv:Mat to be uchar
cv::Mat invert_image_without_opencl(cv::Mat image) {
    int width = image.cols;
    int height = image.rows;
    cv::Mat inverted_image(height, width, CV_8UC3);
    for(int i = 0; i < height; ++i) {
        for(int j = 0; j < width; ++j) {
            cv::Vec3b pixel = image.at<cv::Vec3b>(i, j);
            inverted_image.at<cv::Vec3b>(i,j) = cv::Vec3b(~pixel[0], ~pixel[1], ~pixel[2]);
        }
    }
    return inverted_image;
}












