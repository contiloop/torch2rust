// SPDX-License-Identifier: BSD-3-Clause

use torch2rust::Tensor;

#[test]
fn remainder_traits_use_the_same_overloads_as_the_named_functions() {
    let mut a = Tensor::from_slice(&[-7i64, 7, -7, 7], [4]);
    let b = Tensor::from_slice(&[3i64, -3, -3, 3], [4]);
    let expected = a.remainder(&b);
    assert!((&a % &b).equal(&expected));
    assert!((&a % -3).equal(&a.remainder_scalar(-3)));
    assert!((-7i64 % &b).equal(&torch2rust::remainder_scalar_tensor(-7, &b)));
    let alias = a.shallow_clone();
    let initial = a.try_version().unwrap();
    a %= &b;
    assert!(alias.is_same(&a));
    assert!(alias.equal(&expected));
    assert_eq!(a.try_version().unwrap(), initial + 1);
}
