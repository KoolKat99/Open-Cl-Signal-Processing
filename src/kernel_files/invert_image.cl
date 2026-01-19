// invert_image.cl

__kernel void invert_image(__global const uchar* pixel, __global uchar* new_pixel) {
    //bitwise not operation
    new_pixel[get_global_id(0)] = ~pixel[get_global_id(0)];
}