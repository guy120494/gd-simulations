#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>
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
//   2 = Adam with eps = 0 ("adam0"). Its update is unchanged when the moments are scaled as m -> a m, s -> a^2 s,
//       so the gradient is computed relative to the largest loss factor exp(L) and the moments are stored relative
//       to a running scale e^scale. This keeps the run finite after the loss itself underflows (loss ~ exp(-c t)).
//       A coordinate whose second moment is still exactly 0 is not moved (plain eps = 0 Adam would give 0/0).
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
        const bool adam=optimizer[run]==1, adam0=optimizer[run]==2;
        const int np=train_output[run] ? 6 : 4;
        double m[6]={0,0,0,0,0,0}, s[6]={0,0,0,0,0,0};
        double bc1=1.0, bc2=1.0;            // beta1^t, beta2^t
        double scale=-std::numeric_limits<double>::infinity();   // adam0: true moments are e^scale m, e^(2 scale) s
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
            double em, ep, L=0.0;           // loss factors; adam0 uses them divided by e^L
            if (adam0) {
                if (!std::isfinite(fm) || !std::isfinite(fp)) {
                    status[run]=2; stop_step[run]=t; break;
                }
                L=std::max(fm,-fp);
                em=std::exp(fm-L); ep=std::exp(-fp-L);
            } else {
                em=std::exp(fm); ep=std::exp(-fp);
                if (!std::isfinite(em) || !std::isfinite(ep)) {
                    status[run]=2; stop_step[run]=t; break;
                }
            }
            if (t==filter_step && 0.5*(std::exp(fm)+std::exp(-fp))>=filter_loss) {
                status[run]=1; stop_step[run]=t; break;
            }
            if (t==checkpoints[k-1]) {stop_step[run]=t; break;}
            const double cm=0.5*em, cp=-0.5*ep;
            const double gm1=zm1>0 ? cm : 0.0, gp1=zp1>0 ? cp : 0.0;
            const double gm2=zm2>0 ? cm : 0.0, gp2=zp2>0 ? cp : 0.0;
            const double dw1=r*v1*(-gm1+gp1), db1=v1*(gm1+gp1);
            const double dw2=r*v2*(-gm2+gp2), db2=v2*(gm2+gp2);
            const double dv1=cm*rm1+cp*rp1, dv2=cm*rm2+cp*rp2;
            if (!adam && !adam0) {
                w1-=eta*dw1; b1-=eta*db1; w2-=eta*dw2; b2-=eta*db2;
                if (train_output[run]) {v1-=eta*dv1; v2-=eta*dv2;}
            } else if (adam) {
                bc1*=beta1; bc2*=beta2;
                const double c1=1.0-bc1, c2=1.0-bc2;
                auto step=[&](int j, double g) {   // Adam step for parameter j with gradient g
                    m[j]=beta1*m[j]+(1.0-beta1)*g;
                    s[j]=beta2*s[j]+(1.0-beta2)*g*g;
                    return eta*(m[j]/c1)/(std::sqrt(s[j]/c2)+eps);
                };
                w1-=step(0,dw1); b1-=step(1,db1); w2-=step(2,dw2); b2-=step(3,db2);
                if (train_output[run]) {v1-=step(4,dv1); v2-=step(5,dv2);}
            } else {                        // adam0: gradient here is the true gradient times e^-L
                bc1*=beta1; bc2*=beta2;
                const double c1=1.0-bc1, c2=1.0-bc2;
                if (L>scale) {              // express the moments relative to the larger scale e^L
                    const double a=std::exp(scale-L);
                    for (int j=0; j<np; ++j) {m[j]*=a; s[j]*=a; s[j]*=a;}
                    scale=L;
                }
                const double f=std::exp(L-scale);
                const double g[6]={f*dw1, f*db1, f*dw2, f*db2, f*dv1, f*dv2};
                double u[6]={0,0,0,0,0,0}, smax=0.0;
                for (int j=0; j<np; ++j) {
                    m[j]=beta1*m[j]+(1.0-beta1)*g[j];
                    s[j]=beta2*s[j]+(1.0-beta2)*g[j]*g[j];
                    if (s[j]>0.0) u[j]=eta*(m[j]/c1)/std::sqrt(s[j]/c2);
                    smax=std::max(smax,s[j]);
                }
                w1-=u[0]; b1-=u[1]; w2-=u[2]; b2-=u[3]; v1-=u[4]; v2-=u[5];
                if (smax>0.0 && smax<1e-200) {   // rescale before the stored moments underflow
                    const double a=1.0/std::sqrt(smax);
                    for (int j=0; j<np; ++j) {m[j]*=a; s[j]/=smax;}
                    scale+=std::log(std::sqrt(smax));
                }
            }
        }
    }
}
