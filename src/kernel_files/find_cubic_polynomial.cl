// find_cubic_polynomial.cl
//we need 3 variables, preferably we want 
//we will also use float4
/*
struct {
    float x;
    float y;
    float z;
    float w;
}
*/
//it will make my life easier if i make a helper function here however it will use more memory since we cant pass by reference
float4 calculate_cubic(const float4 pos) {
    //would be more efficient if we initialized with everything in coef like this float4 coef = (float4)({coef.x}, blah, 0.0f, 0.0f);
    float4 coef = (float4)(0.0f);
    coef.x = (-0.1666f) * pos.x +   (0.5f)*pos.y + (-0.5f)* pos.z + (0.1666f) * pos.w;
    coef.y = (0.5f)     * pos.x -          pos.y + (0.5f) * pos.z;
    coef.z = (-0.3333)  * pos.x +  (-0.5f)*pos.y +          pos.z + (-0.1666f)* pos.w;
    coef.w =                               pos.y;
    return coef;
}




__kernel void find_cubic_polynomial(__global const float4* position, __global float4* coefficients) {

    //perform matrix multiplication first with 1/6 *
    /*
        -1,  3, -3,  1,
         3, -6,  3,  0,
        -2, -3,  6, -1,
         0,  6,  0,  0
    ); We multiply this by our position data to find our cubic
    */
    //this just performs matrix mutliplication which find coefficients
    // coefficients[get_global_id(0)].x = (-0.1666)*position[get_global_id(0)].x + (0.5)*position[get_global_id(0)].y + (-0.5)*position[get_global_id(0)].z + (0.1666)*position[get_global_id(0)].w;
    // coefficients[get_global_id(0)].y = (0.5)*position[get_global_id(0)].x + (-1.0)*position[get_global_id(0)].y + (0.5)*position[get_global_id(0)].z;
    // coefficients[get_global_id(0)].z = (-0.3333)*position[get_global_id(0)].x + (-0.5)*position[get_global_id(0)].y + (1.0)*position[get_global_id(0)].z + (-0.1666)*position[get_global_id(0)].w;
    // coefficients[get_global_id(0)].w =  (1.0)*position[get_global_id(0)].y;
    coefficients[get_global_id(0)] = calculate_cubic(position[get_global_id(0)]);

}