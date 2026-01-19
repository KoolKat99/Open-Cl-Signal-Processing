#include <iostream>
#include <CL/cl.h>
#include <CL/opencl.hpp>
#include <curl/curl.h>
#include <opencv2/opencv.hpp>

//definining functions 
cv::Mat bicubic_resizing(cv::Mat n_image, int new_row, int new_col);
cv::Mat load_image(const std::string& path, int flags);
void save_image(const std::string& path, cv::Mat image);
uchar compute_cubic_value(const double &x, cv::Vec<short, 4>& vec);
cv::Vec<short, 4> turn_mat_into_vec(const cv::Mat& matrix);
size_t WriteCallback(void* contents, size_t size, size_t nmemb, void* userp);
cv::Mat download_image(const std::string& url);

// call by doing (./Bilinear_Resizing <rows> <cols> <file_name>)
int main(int argc, char** argv) {

    // user inputed some image to do linear interpolation on
    if(argc > 1) {
        int rows = std::stoi(argv[1]);
        int cols = std::stoi(argv[2]);
        std::string file_name = argv[3];
    }

    int rows = 1000;
    int cols = 1000;

    //grab with curl

    cv::Mat img = download_image("");
    // Show image or do other processing

    //cv::Mat new_img = bicubic_resizing(img, rows, cols);

    //cv::imshow("Downloaded Image", new_img);
    cv::imshow("Downloaded Image", img);
    cv::waitKey(0);

    return 0;

}


cv::Mat load_image(const std::string& path, int flags = cv::IMREAD_COLOR) {
    cv::Mat image = cv::imread(path, flags);

    if(image.empty()) {
        std::cerr << "Image cannot be read : " << path << std::endl;
        exit(1);
    }
    return image;

}


void save_image(const std::string& path, cv::Mat image) {
    if(cv::imwrite(path, image)) {
        std::cout << "File succesfuly saved" << std::endl;
    } else {
        std::cerr << "Image failed to save : " << path << std::endl;
        exit(1);
    }
}



/*
We are doing the following in order to find our cubic polynomial, solving for coefficients a,b,c,d

         A           *    X     =      B
[
 [  0,  0,  0,  1],      [a,        [img(0),
 [  1,  1,  1,  1],  *    b,    =    img(1),
 [  8,  4,  2,  1],       c,         img(2),
 [ 27,  9,  3,  1]]       d,]        img(3)]
*/

/*
            A^-1

      [ [ -1 ,   3 ,  -3 ,  1 ],
1/6 *   [  3 ,  -6 ,   3 ,  0 ],
        [ -2 ,  -3 ,   6 , -1 ],
        [  0 ,   6 ,   0 ,  0 ] ]

  This is our inverse matrix that we will multiply to find coefficients
*/


//we can optimize even further in the future when we consider points that are on the same cubic polynomial

cv::Mat bicubic_resizing(cv::Mat n_image, int new_row, int new_col) {
    //first copy to gpu
    //cv::UMat image;
    //n_image.copyTo(image);

    //grab cols and rows
    int old_row = n_image.rows;
    int old_col = n_image.cols;

    // init new image as grayscale
    cv::Mat new_image(new_row, new_col, CV_8UC1);


    //first need to do cubic interpolation on everything where we get a matrix with functions
    //we make a type that is a signed short, with 8 channels
    int type = CV_MAKETYPE(CV_16S, 4);
    cv::Mat vertical_cubic_matrix(old_row, old_col + 3, type, cv::Scalar(0));
    cv::Mat horizontal_cubic_matrix(old_row, old_col + 3, type, cv::Scalar(0));
    /*
            Indexing range of vert and horz cubic_matrix
            our original matrix is size 3x3 then padding has a * attached
            j→  0*   1    2    3    4*   5*
        i   +---------------------------------
        ↓   0 | [*]  [A]  [A]  [A]  [*]  [*]
            1 | [*]  [A]  [A]  [A]  [*]  [*]
            2 | [*]  [A]  [A]  [A]  [*]  [*]
    */

    //Inverse matrix
    cv::Mat inverse_matrix = (cv::Mat_<short>(4, 4) <<
        -1,  3, -3,  1,
         3, -6,  3,  0,
        -2, -3,  6, -1,
         0,  6,  0,  0
    );


    


    //this is where parallelism comes in handy
    int actual_row_stop = old_row - 1;
    int actual_col_stop = old_col - 1;
    for(int i = 0; i < old_row; ++i) {
        for(int j = -2; j < old_col + 1; ++j) {

            /////implement von-neumann conditions/////

            //corresponds to vertical cubic polynomial
            int i_1 = std::clamp(i - 1, 0, actual_row_stop); 
            int i_2 = std::clamp(i, 0, actual_row_stop);
            int i_3 = std::clamp(i + 1, 0, actual_row_stop);
            int i_4 = std::clamp(i + 2, 0, actual_row_stop);

            //creating b matrix
            //n_image which is uchar should auto convert to short in the initialization
            cv::Mat b_row_matrix = (cv::Mat_<short>(4, 1) <<
                n_image.at<uchar>(i_1, j),
                n_image.at<uchar>(i_2, j),
                n_image.at<uchar>(i_3, j),
                n_image.at<uchar>(i_4, j)
            );


            //perform matrix multiplication to get cubic coefficients
            //cubic_matrix should be of size cv::Mat_<short>(4, 1)
            
            //so now what we do is save this cubic polynomial into another matrix
            vertical_cubic_matrix.at<cv::Vec<short,4>>(i, j) = turn_mat_into_vec(inverse_matrix * b_row_matrix);

        }
    }



    //figure out placement of every new point
    double dy = static_cast<double>(old_row)/static_cast<double>(new_row);
    double dx = static_cast<double>(old_col)/static_cast<double>(new_col);

    for(int i = 0; i < new_row; ++i) {
        for(int j = 0; j < new_col; ++j) {
            double exact_row_pos = i*dy;
            double exact_col_pos = j*dx;

            int curr_row = floor(exact_row_pos);
            int curr_col = floor(exact_col_pos);

            double vertical_diff = i*dy - static_cast<double>(curr_row) + 1.0;
            double horizontal_diff = j*dx - static_cast<double>(curr_col) + 1.0;
            
            
            
            //since vertical_cubic_matrix has padding then we have to add 2
            /*
            Indexing range of vert and horz cubic_matrix
            our original matrix is size 3x3 then padding has a * attached
            j→  0*   1    2    3    4*   5*
        i   +---------------------------------
        ↓   0 | [*]  [A]  [A]  [A]  [*]  [*]
            1 | [*]  [A]  [A]  [A]  [*]  [*]
            2 | [*]  [A]  [A]  [A]  [*]  [*]
            */

            //lets find vertical one first, we will call (vertical cubic points f) and (horizontal cubic points g)
            uchar f_1 = compute_cubic_value(vertical_diff, vertical_cubic_matrix.at<cv::Vec<short, 4>>(curr_row, curr_col)); //left of current_col
            uchar f_2 = compute_cubic_value(vertical_diff, vertical_cubic_matrix.at<cv::Vec<short, 4>>(curr_row, curr_col+1)); //at current_col
            uchar f_3 = compute_cubic_value(vertical_diff, vertical_cubic_matrix.at<cv::Vec<short, 4>>(curr_row, curr_col+2)); //right of current_col
            uchar f_4 = compute_cubic_value(vertical_diff, vertical_cubic_matrix.at<cv::Vec<short, 4>>(curr_row, curr_col+3)); //2 right of current_col

            //turn values into matrix
            cv::Mat b_matrix = (cv::Mat_<short>(4, 1) << f_1, f_2, f_3, f_4);

            //compute cubic polynomial of these f values
            cv::Vec<short, 4> vec = turn_mat_into_vec(inverse_matrix * b_matrix);
            new_image.at<uchar>(i,j) = compute_cubic_value(horizontal_diff, vec);

        }
    }

    return new_image;
}




//holds cubic polynomial coefficients so we can evaluate at a certain point
uchar compute_cubic_value(const double &x, cv::Vec<short, 4>& vec) {

    //we will multiply by 1/6 because of our inverse matrix in cubic resizing
    return floor((0.166667)*(vec[0]*pow(x, 3) + vec[1]*pow(x, 2) + vec[2]*x + vec[3]));

}


cv::Vec<short, 4> turn_mat_into_vec(const cv::Mat& matrix) {
    return cv::Vec<short, 4>(
                matrix.at<short>(0,0),
                matrix.at<short>(1,0),
                matrix.at<short>(2,0),
                matrix.at<short>(3,0)
            );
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




