import copy
import unittest

from gpx_recipe.preparation.forced_symmetry_certificate import certify_group_extension

I = [[1,0,0],[0,1,0],[0,0,1]]
INV = [[-1,0,0],[0,-1,0],[0,0,-1]]
MIRROR = [[-1,0,0],[0,1,0],[0,0,1]]
FRAME = dict(basis_rows=I, origin=[0,0,0])
IDENTITY = dict(rotation=I, translation=[0,0,0])
INVERSION = dict(rotation=INV, translation=[0,0,0])
REFLECTION = dict(rotation=MIRROR, translation=[0,0,0])


def site(x, species='X', occupancy='1', uiso='1/100'):
    return dict(fractional=x, species=species, occupancy=occupancy, uiso=uiso)


def fixture():
    return dict(sites=[site([0,0,0]),site(['1/4',0,0]),site(['3/4',0,0])],
        atomic_basis=[[0],[0],[0],[1],[0],[0],[-1],[0],[0]],
        metric_basis=[[1],[1],[1],[0],[0],[0]], reference_metric=[1,1,1,0,0,0],
        reference_frame=copy.deepcopy(FRAME), operation_frame=copy.deepcopy(FRAME),
        operations=[copy.deepcopy(IDENTITY),copy.deepcopy(INVERSION)],
        required_operations=[copy.deepcopy(IDENTITY)],
        completeness=dict(reference='a'*64, atomic='b'*64, metric='c'*64),
        aliases=[dict(group=[2,1],source='first'),dict(group=[2,1],source='second')])


class ForcedSymmetryCertificateTests(unittest.TestCase):
    def test_complete_subspace_fixed_without_states(self):
        p=fixture();before=copy.deepcopy(p);r=certify_group_extension(**p)
        self.assertTrue(r['conditional_certificate']);self.assertEqual(r['forced_extra_operations'],1)
        self.assertFalse(r['globally_maximal_group_proven']);self.assertEqual(r['native_calls'],0)
        self.assertEqual(r['state_classifications'],0);self.assertEqual(p,before)

    def test_one_allowed_mode_breaks_extra_operation(self):
        p=fixture();p['atomic_basis'][6]=[1]
        r=certify_group_extension(**p)
        self.assertFalse(r['conditional_certificate']);self.assertFalse(r['checks'][1]['fixes_all_atomic_columns'])
        self.assertIsNone(r['forced_extra_operations'])

    def test_metric_mode_breaks_mirror(self):
        p=fixture();p['operations']=[IDENTITY,REFLECTION];p['metric_basis']=[[0],[0],[0],[1],[0],[0]]
        r=certify_group_extension(**p);self.assertFalse(r['conditional_certificate'])
        self.assertFalse(r['checks'][1]['fixes_reference_and_all_metric_columns'])

    def test_noninvariant_reference(self):
        p=fixture();p['sites'][1]['fractional']=['1/8',0,0]
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_exact_occupancy_is_part_of_permutation(self):
        p=fixture();p['sites'][1]['occupancy']='1/2'
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_exact_uiso_is_part_of_permutation(self):
        p=fixture();p['sites'][1]['uiso']='1000000001/100000000000'
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_species_is_part_of_permutation(self):
        p=fixture();p['sites'][1]['species']='Y'
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_basis_origin_mapping(self):
        p=fixture();p.update(sites=[site(['1/4',0,0])],atomic_basis=[[],[],[]])
        p['operation_frame']['origin']=['1/4',0,0]
        r=certify_group_extension(**p);self.assertTrue(r['conditional_certificate'])
        self.assertEqual(r['checks'][1]['translation'],['1/2','0','0'])

    def test_integer_parent_translation_not_discarded_in_supercell(self):
        p=fixture();frame=dict(basis_rows=[[3,0,0],[0,1,0],[0,0,1]],origin=[0,0,0])
        p.update(sites=[site(['1/3',0,0])],atomic_basis=[[],[],[]],
            reference_frame=frame,operation_frame=copy.deepcopy(frame),
            parent_alignment=dict(rotation=I,translation=[1,0,0]))
        r=certify_group_extension(**p);self.assertTrue(r['conditional_certificate'])
        self.assertEqual(r['checks'][1]['translation'],['2/3','0','0'])

    def test_negative_frame_orientation_is_explicit(self):
        p=fixture();p['operation_frame']['basis_rows']=MIRROR
        self.assertTrue(certify_group_extension(**p)['conditional_certificate'])

    def test_site_reordering_preserves_certificate(self):
        p=fixture();p['sites']=p['sites'][::-1]
        rows=p['atomic_basis'];p['atomic_basis']=rows[6:9]+rows[3:6]+rows[:3]
        self.assertTrue(certify_group_extension(**p)['conditional_certificate'])

    def test_aliases_retained_separately_and_copied(self):
        p=fixture();r=certify_group_extension(**p)
        self.assertEqual(r['aliases'],p['aliases']);self.assertEqual(len(r['aliases']),2)
        r['aliases'][0]['source']='changed';self.assertEqual(p['aliases'][0]['source'],'first')

    def test_alias_mapping_not_silently_iterated(self):
        p=fixture();p['aliases']={'hidden':'record'}
        with self.assertRaisesRegex(ValueError,'alias roster'):certify_group_extension(**p)

    def test_nonorthogonal_reciprocal_metric_mapping(self):
        p=fixture();p.update(sites=[site([0,0,0])],atomic_basis=[[],[],[]])
        p['operations']=[IDENTITY,REFLECTION]
        p['reference_frame']['basis_rows']=[[1,0,0],[1,1,0],[0,0,1]]
        p['reference_metric']=[2,1,1,-2,0,0]
        p['metric_basis']=[[2],[1],[1],[-2],[0],[0]]
        r=certify_group_extension(**p)
        self.assertTrue(r['conditional_certificate'])
        self.assertEqual(r['checks'][1]['rotation'],[['-1','-2','0'],['0','1','0'],['0','0','1']])

    def test_nonorthogonal_direct_metric_is_not_reciprocal(self):
        p=fixture();p.update(sites=[site([0,0,0])],atomic_basis=[[],[],[]])
        p['operations']=[IDENTITY,REFLECTION]
        p['reference_frame']['basis_rows']=[[1,0,0],[1,1,0],[0,0,1]]
        p['reference_metric']=[1,2,1,2,0,0]
        p['metric_basis']=[[1],[2],[1],[2],[0],[0]]
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_scalar_first_basis_row_is_value_error(self):
        p=fixture();p['atomic_basis']=[0]*9
        with self.assertRaises(ValueError):certify_group_extension(**p)

    def test_nonclosed_group_rejected(self):
        p=fixture();p['operations']=[IDENTITY,dict(rotation=[[0,-1,0],[1,0,0],[0,0,1]],translation=[0,0,0])]
        with self.assertRaisesRegex(ValueError,'closed'):certify_group_extension(**p)

    def test_duplicate_operations_rejected(self):
        p=fixture();p['operations'].append(copy.deepcopy(INVERSION))
        with self.assertRaisesRegex(ValueError,'Unique'):certify_group_extension(**p)

    def test_required_hypothesis_not_contained(self):
        p=fixture();p['required_operations']=[IDENTITY,REFLECTION]
        r=certify_group_extension(**p);self.assertFalse(r['original_hypothesis_contained'])
        self.assertFalse(r['conditional_certificate'])

    def test_floating_input_rejected(self):
        p=fixture();p['atomic_basis'][3]=[0.1]
        with self.assertRaisesRegex(ValueError,'Exact'):certify_group_extension(**p)

    def test_singular_frame_rejected(self):
        p=fixture();p['reference_frame']['basis_rows']=[[0,0,0],[0,1,0],[0,0,1]]
        with self.assertRaisesRegex(ValueError,'Nonsingular'):certify_group_extension(**p)

    def test_dependent_columns_rejected(self):
        p=fixture();p['atomic_basis']=[r+r for r in p['atomic_basis']]
        with self.assertRaisesRegex(ValueError,'Independent'):certify_group_extension(**p)

    def test_missing_completeness_authority_rejected(self):
        p=fixture();p['completeness'].pop('atomic')
        with self.assertRaisesRegex(ValueError,'completeness'):certify_group_extension(**p)

    def test_overlapping_mixture_rejected(self):
        p=fixture();p['sites'][1]['fractional']=[0,0,0]
        with self.assertRaisesRegex(ValueError,'Overlapping'):certify_group_extension(**p)

    def test_reference_metric_checked_even_with_empty_metric_space(self):
        p=fixture();p['operations']=[IDENTITY,REFLECTION];p['metric_basis']=[[]for _ in range(6)]
        p['reference_metric']=[1,1,1,'1/2',0,0]
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_nonpositive_metric_rejected(self):
        p=fixture();p['reference_metric']=[1,1,-1,0,0,0]
        with self.assertRaisesRegex(ValueError,'Positive'):certify_group_extension(**p)

    def test_tiny_exact_displacement_never_toleranced_away(self):
        p=fixture();p['atomic_basis'][6]=['-1000000000001/1000000000000']
        self.assertFalse(certify_group_extension(**p)['conditional_certificate'])

    def test_noninteger_operation_rejected(self):
        p=fixture();p['operations'][1]['rotation'][0][0]='1/2'
        with self.assertRaisesRegex(ValueError,'Integral'):certify_group_extension(**p)

    def test_nonmatching_cell_mapping_rejected(self):
        p=fixture();p['operation_frame']['basis_rows']=[[2,0,0],[0,1,0],[0,0,1]]
        p['operations']=[IDENTITY,dict(rotation=[[0,1,0],[1,0,0],[0,0,1]],translation=[0,0,0])]
        with self.assertRaisesRegex(ValueError,'reference cell'):certify_group_extension(**p)


if __name__ == '__main__':
    unittest.main()
