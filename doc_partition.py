
from unstructured.partition.pdf import partition_pdf


def partition_document(file_path):
    """Extract elements from PDF using unstructured"""
    print(f"📄 Partitioning document: {file_path}")

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
        languages=["eng"]
    )

    print(f"✅ Extracted {len(elements)} elements")
    print(elements)

    # print(set([str(type(el)) for el in elements]))
    #
    # print(elements[36].to_dict())

    # Gather all images
    # images = [element for element in elements if element.category == 'Image']
    # print(f"Found {len(images)} images")
    #
    # images[0].to_dict()

    return elements
