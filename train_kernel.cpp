#include <cmath>
#include <cstdint>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define KERNEL_EXPORT extern "C" __declspec(dllexport)
#else
#define KERNEL_EXPORT extern "C"
#endif

// Parameters are [w1,b1,w2,b2,v1,v2]. All six gradients use the old iterate.
// Data are (-r,-1) and (r,1), with r = radius[run].
// optimizer[run]: 0 = gradient descent, 1 = Adam (beta1, beta2, eps; bias-corrected, moments start at 0).
// With fixed output weights, v1 and v2 are not updated and their Adam moments are unused.
KERNEL_EXPORT void train_batch(const double* initial, const double* lr, const double* radius,
    const int* train_output, const int* optimizer, int n, const int64_t* checkpoints, int k,
    int64_t filter_step, double filter_loss, int threads, double beta1, double beta2, double eps,
    double* snapshots, int* status, int64_t* stop_step) {
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    #pragma omp parallel for schedule(dynamic,1)
    for (int run=0; run<n; ++run) {
        double w1=initial[6*run], b1=initial[6*run+1];
        double w2=initial[6*run+2], b2=initial[6*run+3];
        double v1=initial[6*run+4], v2=initial[6*run+5];
        const double eta=lr[run], r=radius[run];
        const bool adam=optimizer[run]==1;
        double m[6]={0,0,0,0,0,0}, s[6]={0,0,0,0,0,0};
        double bc1=1.0, bc2=1.0;            // beta1^t, beta2^t
        int next=0;
        status[run]=0;
        for (int64_t t=0; t<=checkpoints[k-1]; ++t) {
            if (next<k && t==checkpoints[next]) {
                double* dst=snapshots+((int64_t)run*k+next)*6;
                dst[0]=w1; dst[1]=b1; dst[2]=w2; dst[3]=b2; dst[4]=v1; dst[5]=v2;
                ++next;
            }
            const double zm1=-r*w1+b1, zp1=r*w1+b1;
            const double zm2=-r*w2+b2, zp2=r*w2+b2;
            const double rm1=std::max(zm1,0.0), rp1=std::max(zp1,0.0);
            const double rm2=std::max(zm2,0.0), rp2=std::max(zp2,0.0);
            const double fm=v1*rm1+v2*rm2, fp=v1*rp1+v2*rp2;
            const double em=std::exp(fm), ep=std::exp(-fp);
            if (!std::isfinite(em) || !std::isfinite(ep)) {
                status[run]=2; stop_step[run]=t; break;
            }
            if (t==filter_step && 0.5*(em+ep)>=filter_loss) {
                status[run]=1; stop_step[run]=t; break;
            }
            if (t==checkpoints[k-1]) {stop_step[run]=t; break;}
            const double cm=0.5*em, cp=-0.5*ep;
            const double gm1=zm1>0 ? cm : 0.0, gp1=zp1>0 ? cp : 0.0;
            const double gm2=zm2>0 ? cm : 0.0, gp2=zp2>0 ? cp : 0.0;
            const double dw1=r*v1*(-gm1+gp1), db1=v1*(gm1+gp1);
            const double dw2=r*v2*(-gm2+gp2), db2=v2*(gm2+gp2);
            const double dv1=cm*rm1+cp*rp1, dv2=cm*rm2+cp*rp2;
            if (!adam) {
                w1-=eta*dw1; b1-=eta*db1; w2-=eta*dw2; b2-=eta*db2;
                if (train_output[run]) {v1-=eta*dv1; v2-=eta*dv2;}
            } else {
                bc1*=beta1; bc2*=beta2;
                const double c1=1.0-bc1, c2=1.0-bc2;
                auto step=[&](int j, double g) {   // Adam step for parameter j with gradient g
                    m[j]=beta1*m[j]+(1.0-beta1)*g;
                    s[j]=beta2*s[j]+(1.0-beta2)*g*g;
                    return eta*(m[j]/c1)/(std::sqrt(s[j]/c2)+eps);
                };
                w1-=step(0,dw1); b1-=step(1,db1); w2-=step(2,dw2); b2-=step(3,db2);
                if (train_output[run]) {v1-=step(4,dv1); v2-=step(5,dv2);}
            }
        }
    }
}
