#include <smmintrin.h>

struct vector4
{
public:
    __m128 d;

    vector4(float x, float y, float z)
    {
        d = _mm_set_ps(0.0f, z, y, x);
    }

    vector4(float x, float y, float z, float w)
    {
        d = _mm_set_ps(w, z, y, x);
    }

    float x() const { float r[4]; _mm_storeu_ps(r, d); return r[0]; }
    float y() const { float r[4]; _mm_storeu_ps(r, d); return r[1]; }
    float z() const { float r[4]; _mm_storeu_ps(r, d); return r[2]; }
    float w() const { float r[4]; _mm_storeu_ps(r, d); return r[3]; }

    //task2

    vector4& add(const vector4 &other)
    {
        d = _mm_add_ps(d, other.d);
        return *this;
    }

    vector4& add(float x, float y, float z)
    {
        __m128 o = _mm_set_ps(0.0f, z, y, x);
        d = _mm_add_ps(d, o);
        return *this;
    }

    vector4& sub(const vector4 &other)
    {
        d = _mm_sub_ps(d, other.d);
        return *this;
    }

    vector4& sub(float x, float y, float z)
    {
        __m128 o = _mm_set_ps(0.0f, z, y, x);
        d = _mm_sub_ps(d, o);
        return *this;
    }

    //task3

    vector4& mul(float scale)
    {
        __m128 s = _mm_set1_ps(scale);
        d = _mm_mul_ps(d, s);
        return *this;
    }

    vector4& mul(float scale, float w_scale)
    {
        __m128 s = _mm_set_ps(w_scale, scale, scale, scale);
        d = _mm_mul_ps(d, s);
        return *this;
    }

    vector4& div(float scale)
    {
        __m128 s = _mm_set1_ps(scale);
        d = _mm_div_ps(d, s);
        return *this;
    }

    vector4& div(float scale, float w_scale)
    {
        __m128 s = _mm_set_ps(w_scale, scale, scale, scale);
        d = _mm_div_ps(d, s);
        return *this;
    }

    //task4

    vector4& dot(const vector4 &other)
    {
        d = _mm_dp_ps(d, other.d, 0xff);
        return *this;
    }

    vector4& dot(float x, float y, float z)
    {
        __m128 o = _mm_set_ps(0.0f, z, y, x);
        d = _mm_dp_ps(d, o, 0x7f);
        return *this;
    }

    //task5

    float magnitude() const
    {
        __m128 dp = _mm_dp_ps(d, d, 0xff);
        __m128 sq = _mm_sqrt_ps(dp);
        float r[4];
        _mm_storeu_ps(r, sq);
        return r[0];
    }

    float magnitude_square() const
    {
        __m128 dp = _mm_dp_ps(d, d, 0xff);
        float r[4];
        _mm_storeu_ps(r, dp);
        return r[0];
    }

    //task6

    vector4& normalize()
    {
        __m128 dp = _mm_dp_ps(d, d, 0xff);
        __m128 sq = _mm_sqrt_ps(dp);
        d = _mm_div_ps(d, sq);
        return *this;
    }
};
