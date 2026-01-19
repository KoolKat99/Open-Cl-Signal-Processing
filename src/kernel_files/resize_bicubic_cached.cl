// resize_bicubic_cached.cl




//holds cubic polynomial coefficients so we can evaluate at a certain point
float evaluate_cubic_at_value(const float4 coef_array, const float pos) {
    return  coef_array.x* pos * pos * pos + 
            coef_array.y* pos * pos +
            coef_array.z* pos + 
            coef_array.w;
}




//This function will take 4 cubic polynomaisl and the dx,dy position and output the value
__kernel void resize_bicubic_cached(__global const float4* array0, 
                                    __global const float4* array1,
                                    __global const float4* array2, 
                                    __global const float4* array3,
                                    __global const float* dx, 
                                    __global const float* dy,
                                    __global float* new_value) {

    //since buffer cant be nested then our input id will be some flattened matrix and dx and dy will be < 1 most likely so we have to floor first
    //so our dx and dy will be something like some difference since we already have our cubic polynomials

    //we will evaluate our cubics at dy then make a new cubic, then evaluate at dx
    int gid = get_global_id(0);
    //float4 new_cubic_pos = (float4)(0.0f);
    float4 new_cubic_pos;
    

    //we calculate each on at 1.0+dx or 1.0+dy
    float dy_one = dy[gid] + 1.0f;
    new_cubic_pos.x = evaluate_cubic_at_value(array0[gid], dy_one);
    new_cubic_pos.y = evaluate_cubic_at_value(array1[gid], dy_one);
    new_cubic_pos.z = evaluate_cubic_at_value(array2[gid], dy_one);
    new_cubic_pos.w = evaluate_cubic_at_value(array3[gid], dy_one);

    //then easily calculate last cubic
    float4 horizontal_cubic = calculate_cubic(new_cubic_pos);

    new_value[gid] = evaluate_cubic_at_value(horizontal_cubic, (1.0f + dx[gid]));
}