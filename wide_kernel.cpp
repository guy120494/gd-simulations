#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <vector>

#ifdef _WIN32
#define KERNEL_EXPORT extern "C" __declspec(dllexport)
#else
#define KERNEL_EXPORT extern "C"
#endif

// Run F: one full-batch run of f(x) = sum_j v_j ReLU(W_j . x + b_j) on n points in R^d, mean exponential loss.
// Parameters theta = [W (width x dim, row-major), b (width), v (width)]; all gradients use the old iterate.
// optimizer: 0 = gradient descent, 1 = Adam (beta1, beta2, eps; bias-corrected, moments start at 0),
//            2 = Adam with eps = 0, gradient and moments kept relative to running scales (as adam0 in train_kernel.cpp).
// train_output = 0 keeps v fixed (its Adam moments are unused).
// status: 0 completed, 1 loss >= filter_loss at filter_step, 2 nonfinite.
KERNEL_EXPORT void train_wide(const double* initial, const double* X, const double* y, int npts, int dim, int width,
    double eta, int train_output, int optimizer, const int64_t* checkpoints, int k,
    int64_t filter_step, double filter_loss, double beta1, double beta2, double eps,
    double* snapshots, int* status, int64_t* stop_step) {
    const int P=width*(dim+2), nW=width*dim;
    const int ntrain=train_output ? P : nW+width;          // v is the last block
    std::vector<double> th(initial, initial+P), g(P), m(P, 0.0), s(P, 0.0), pre((size_t)npts*width), e(npts), z(npts);
    double* W=th.data(); double* b=W+nW; double* v=b+width;
    const bool adam=optimizer==1, adam0=optimizer==2;
    double bc1=1.0, bc2=1.0, scale=-std::numeric_limits<double>::infinity();
    int next=0;
    *status=0;
    for (int64_t t=0; t<=checkpoints[k-1]; ++t) {
        if (next<k && t==checkpoints[next]) {
            std::copy(th.begin(), th.end(), snapshots+(int64_t)next*P);
            ++next;
        }
        bool finite=true;
        for (int i=0; i<npts; ++i) {
            const double* x=X+(size_t)i*dim;
            double f=0.0;
            for (int j=0; j<width; ++j) {
                double a=b[j];
                const double* w=W+(size_t)j*dim;
                for (int l=0; l<dim; ++l) a+=w[l]*x[l];
                pre[(size_t)i*width+j]=a;
                if (a>0.0) f+=v[j]*a;
            }
            z[i]=-y[i]*f;                      // log of the loss factor exp(-y_i f(x_i))
            if (!std::isfinite(z[i])) finite=false;
        }
        double L=0.0;
        if (adam0) {
            if (finite) {
                L=*std::max_element(z.begin(), z.end());
                for (int i=0; i<npts; ++i) e[i]=std::exp(z[i]-L);
            }
        } else {
            for (int i=0; i<npts; ++i) {e[i]=std::exp(z[i]); if (!std::isfinite(e[i])) finite=false;}
        }
        if (!finite) {*status=2; *stop_step=t; break;}
        if (t==filter_step) {
            double loss=0.0;
            for (int i=0; i<npts; ++i) loss+=std::exp(z[i]);
            if (loss/npts>=filter_loss) {*status=1; *stop_step=t; break;}
        }
        if (t==checkpoints[k-1]) {*stop_step=t; break;}
        std::fill(g.begin(), g.end(), 0.0);
        double* gW=g.data(); double* gb=gW+nW; double* gv=gb+width;
        for (int i=0; i<npts; ++i) {
            const double c=-y[i]*e[i]/npts;     // d loss / d f(x_i)  (times e^-L for adam0)
            const double* x=X+(size_t)i*dim;
            for (int j=0; j<width; ++j) {
                const double a=pre[(size_t)i*width+j];
                if (a>0.0) {
                    const double cv=c*v[j];
                    double* gw=gW+(size_t)j*dim;
                    for (int l=0; l<dim; ++l) gw[l]+=cv*x[l];
                    gb[j]+=cv;
                    gv[j]+=c*a;
                }
            }
        }
        if (!adam && !adam0) {
            for (int p=0; p<ntrain; ++p) th[p]-=eta*g[p];
        } else if (adam) {
            bc1*=beta1; bc2*=beta2;
            const double c1=1.0-bc1, c2=1.0-bc2;
            for (int p=0; p<ntrain; ++p) {
                m[p]=beta1*m[p]+(1.0-beta1)*g[p];
                s[p]=beta2*s[p]+(1.0-beta2)*g[p]*g[p];
                th[p]-=eta*(m[p]/c1)/(std::sqrt(s[p]/c2)+eps);
            }
        } else {
            bc1*=beta1; bc2*=beta2;
            const double c1=1.0-bc1, c2=1.0-bc2;
            if (L>scale) {                      // express the moments relative to the larger scale e^L
                const double a=std::exp(scale-L);
                for (int p=0; p<ntrain; ++p) {m[p]*=a; s[p]*=a; s[p]*=a;}
                scale=L;
            }
            const double f=std::exp(L-scale);
            double smax=0.0;
            for (int p=0; p<ntrain; ++p) {      // all gradients use the old iterate: update after the loop
                const double gp=f*g[p];
                m[p]=beta1*m[p]+(1.0-beta1)*gp;
                s[p]=beta2*s[p]+(1.0-beta2)*gp*gp;
                g[p]=s[p]>0.0 ? eta*(m[p]/c1)/std::sqrt(s[p]/c2) : 0.0;
                smax=std::max(smax, s[p]);
            }
            for (int p=0; p<ntrain; ++p) th[p]-=g[p];
            if (smax>0.0 && smax<1e-200) {      // rescale before the stored moments underflow
                const double a=1.0/std::sqrt(smax);
                for (int p=0; p<ntrain; ++p) {m[p]*=a; s[p]/=smax;}
                scale+=std::log(std::sqrt(smax));
            }
        }
    }
}
