// SPDX-License-Identifier: BSD-3-Clause

//! Attaching autograd metadata through the factory. It is registered once per process, so this test
//! has a process of its own.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use torch2rust_c10::{
    AutogradMetaFactory, AutogradMetaInterface, DeviceType, DispatchKey, Result, ScalarType,
    TensorImpl, set_autograd_meta_factory, torch_check,
};

#[derive(Default)]
struct Meta {
    requires_grad: AtomicBool,
    grad: Mutex<Option<Arc<TensorImpl>>>,
}

impl AutogradMetaInterface for Meta {
    fn set_requires_grad(&self, requires_grad: bool, self_impl: &TensorImpl) -> Result<()> {
        torch_check!(!requires_grad || self_impl.dtype().is_floating_type(), "not floating point");
        self.requires_grad.store(requires_grad, Ordering::Relaxed);
        Ok(())
    }
    fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Relaxed)
    }
    fn grad(&self) -> Option<Arc<TensorImpl>> {
        self.grad.lock().unwrap().clone()
    }
    fn set_grad(&self, grad: Option<Arc<TensorImpl>>) {
        *self.grad.lock().unwrap() = grad;
    }
}

struct Factory(AtomicUsize);

impl AutogradMetaFactory for Factory {
    fn make(&self) -> Arc<dyn AutogradMetaInterface> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Arc::new(Meta::default())
    }
}

fn tensor(dtype: ScalarType) -> TensorImpl {
    TensorImpl::without_storage(DispatchKey::Meta.into(), dtype, DeviceType::Meta.into())
}

#[test]
fn the_factory_makes_metadata_when_it_is_needed() {
    static FACTORY: Factory = Factory(AtomicUsize::new(0));
    set_autograd_meta_factory(&FACTORY);

    let x = tensor(ScalarType::Float);
    x.set_requires_grad(false).unwrap();
    assert!(x.autograd_meta().is_none() && x.grad().is_none());
    assert_eq!(FACTORY.0.load(Ordering::Relaxed), 0);

    x.set_requires_grad(true).unwrap();
    assert!(x.requires_grad());
    let grad = Arc::new(tensor(ScalarType::Float));
    x.autograd_meta().unwrap().set_grad(Some(grad.clone()));
    assert!(Arc::ptr_eq(&x.grad().unwrap(), &grad));
    assert!(tensor(ScalarType::Long).set_requires_grad(true).is_err());

    // Threads that need the metadata at the same time end up with the same.
    let (y, barrier) = (tensor(ScalarType::Float), Barrier::new(4));
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    y.set_requires_grad(true).unwrap();
                    y.autograd_meta().unwrap().clone()
                })
            })
            .collect();
        for thread in threads {
            assert!(Arc::ptr_eq(&thread.join().unwrap(), y.autograd_meta().unwrap()));
        }
    });
}
