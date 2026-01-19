//bilinear_resizing.cl


//maximum is 16 at a time due to opencl constraints
//main difference between each method is how float16-8, and float4-2 are called
__kernel void bilinear_resizing_16_opt(__global const float16* x_pos,
                               __global const float16* y_pos, 
                               __global const float4* points, 
                               __global float16* pixel_val, __global bool* x_or_y_optimization) {

    int gid = get_global_id(0);

    if(x_or_y_optimization[gid]) {
        //all the values have the same x cordinate
        float part_a =  (1.0f - x_pos[gid].s0) * points[gid].x;
        float part_b =  (1.0f - x_pos[gid].s0) * points[gid].y;
        float part_c =  x_pos[gid].s0       * points[gid].z;
        float part_d =  x_pos[gid].s0       * points[gid].w;
        float a = part_a + part_c;
        float b = part_b + part_d - part_a - part_c;

        pixel_val[gid] = a + y_pos*b;

    }else {
        //all the values have the same y cordinate
        float part_a =  (1.0f - y_pos[gid].s0) * points[gid].x;
        float part_b =  y_pos[gid].s0       * points[gid].y;
        float part_c =  (1.0f - y_pos[gid].s0) * points[gid].z;
        float part_d =  y_pos[gid].s0       * points[gid].w;
        float a = part_a + part_b;
        float b = part_c + part_d - part_a - part_b;

        pixel_val[gid] = a + x_pos*b;

    }

}

__kernel void bilinear_resizing_8_opt(__global const float8* x_pos,
                               __global const float8* y_pos, 
                               __global const float4* points, 
                               __global float8* pixel_val, __global bool* x_or_y_optimization) {

    int gid = get_global_id(0);

    if(x_or_y_optimization[gid]) {
        //all the values have the same x cordinate
        float part_a =  (1.0f - x_pos[gid].s0) * points[gid].x;
        float part_b =  (1.0f - x_pos[gid].s0) * points[gid].y;
        float part_c =  x_pos[gid].s0       * points[gid].z;
        float part_d =  x_pos[gid].s0       * points[gid].w;
        float a = part_a + part_c;
        float b = part_b + part_d - part_a - part_c;

        pixel_val[gid] = a + y_pos*b;

    }else {
        //all the values have the same y cordinate
        float part_a =  (1.0f - y_pos[gid].s0) * points[gid].x;
        float part_b =  y_pos[gid].s0       * points[gid].y;
        float part_c =  (1.0f - y_pos[gid].s0) * points[gid].z;
        float part_d =  y_pos[gid].s0       * points[gid].w;
        float a = part_a + part_b;
        float b = part_c + part_d - part_a - part_b;

        pixel_val[gid] = a + x_pos*b;

    }

}

__kernel void bilinear_resizing_4_opt(__global const float4* x_pos,
                               __global const float4* y_pos, 
                               __global const float4* points, 
                               __global float4* pixel_val, __global bool* x_or_y_optimization) {

    int gid = get_global_id(0);

    if(x_or_y_optimization[gid]) {
        //all the values have the same x cordinate
        float part_a =  (1.0f - x_pos[gid].x) * points[gid].x;
        float part_b =  (1.0f - x_pos[gid].x) * points[gid].y;
        float part_c =  x_pos[gid].x       * points[gid].z;
        float part_d =  x_pos[gid].x       * points[gid].w;
        float a = part_a + part_c;
        float b = part_b + part_d - part_a - part_c;

        pixel_val[gid] = a + y_pos*b;

    }else {
        //all the values have the same y cordinate
        float part_a =  (1.0f - y_pos[gid].x) * points[gid].x;
        float part_b =  y_pos[gid].x       * points[gid].y;
        float part_c =  (1.0f - y_pos[gid].x) * points[gid].z;
        float part_d =  y_pos[gid].x       * points[gid].w;
        float a = part_a + part_b;
        float b = part_c + part_d - part_a - part_b;

        pixel_val[gid] = a + x_pos*b;

    }

}

__kernel void bilinear_resizing_3_opt(__global const float3* x_pos,
                               __global const float3* y_pos, 
                               __global const float4* points, 
                               __global float3* pixel_val, __global bool* x_or_y_optimization) {

    int gid = get_global_id(0);

    if(x_or_y_optimization[gid]) {
        //all the values have the same x cordinate
        float part_a =  (1.0f - x_pos[gid].x) * points[gid].x;
        float part_b =  (1.0f - x_pos[gid].x) * points[gid].y;
        float part_c =  x_pos[gid].x       * points[gid].z;
        float part_d =  x_pos[gid].x       * points[gid].w;
        float a = part_a + part_c;
        float b = part_b + part_d - part_a - part_c;

        pixel_val[gid] = a + y_pos*b;

    }else {
        //all the values have the same y cordinate
        float part_a =  (1.0f - y_pos[gid].x) * points[gid].x;
        float part_b =  y_pos[gid].x       * points[gid].y;
        float part_c =  (1.0f - y_pos[gid].x) * points[gid].z;
        float part_d =  y_pos[gid].x       * points[gid].w;
        float a = part_a + part_b;
        float b = part_c + part_d - part_a - part_b;

        pixel_val[gid] = a + x_pos*b;

    }

}

__kernel void bilinear_resizing_2_opt(__global const float2* x_pos,
                               __global const float2* y_pos, 
                               __global const float4* points, 
                               __global float2* pixel_val, __global bool* x_or_y_optimization) {

    int gid = get_global_id(0);

    if(x_or_y_optimization[gid]) {
        //all the values have the same x cordinate
        float part_a =  (1.0f - x_pos[gid].x) * points[gid].x;
        float part_b =  (1.0f - x_pos[gid].x) * points[gid].y;
        float part_c =  x_pos[gid].x       * points[gid].z;
        float part_d =  x_pos[gid].x      * points[gid].w;
        float a = part_a + part_c;
        float b = part_b + part_d - part_a - part_c;

        pixel_val[gid] = a + y_pos*b;

    }else {
        //all the values have the same y cordinate
        float part_a =  (1.0f - y_pos[gid].x) * points[gid].x;
        float part_b =  y_pos[gid].x       * points[gid].y;
        float part_c =  (1.0f - y_pos[gid].x) * points[gid].z;
        float part_d =  y_pos[gid].x       * points[gid].w;
        float a = part_a + part_b;
        float b = part_c + part_d - part_a - part_b;

        pixel_val[gid] = a + x_pos*b;

    }

}





/*
X ------ Y
|        |
|        |
|        |
Z ------ W
*/
//This is the normal bilinear_resizing_method that doesn't include any of the location computation just pixel value
__kernel void bilinear_resizing(__global const float* dx,
                               __global const float* dy, 
                               __global const float4* points, 
                               __global float* pixel_val) {

    int gid = get_global_id(0);
    pixel_val[gid] = (1 - dx[gid]) * (1 - dy[gid]) * points[gid].x +
                     (1 - dx[gid]) * dy[gid] *       points[gid].y +
                     dx[gid] * (1 - dy[gid]) *       points[gid].z +
                     dx[gid] * dy[gid] *             points[gid].w;

}