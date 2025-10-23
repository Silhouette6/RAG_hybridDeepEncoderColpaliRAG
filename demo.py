"""
DeepEncoder + ColPali Hybrid RAG Demo

This demo showcases the hybrid architecture combining:
- DeepSeek-OCR's compression capabilities (currently mocked)
- ColPali's visual retrieval system

Run this script to see the performance comparison between:
1. Pure DeepEncoder RAG
2. Hybrid DeepEncoder + ColPali RAG
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

import torch
import numpy as np
from PIL import Image
import lancedb
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
from varag.rag import DeepEncoderRAG, HybridDeepEncoderColpaliRAG
from varag.utils import get_model_colpali
import time
import logging


def get_device():
    """获取可用设备"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


class MockDeepEncoder:
    """
    Mock DeepSeek-OCR DeepEncoder for demonstration
    实际使用时需要替换为真实的DeepSeek-OCR API
    """
    
    def __init__(self, compression_ratio=10):
        self.compression_ratio = compression_ratio
    
    def compress(self, file_path, compression_ratio=None):
        """模拟文档压缩"""
        print(f"Mock: Compressing {file_path} with ratio {compression_ratio or self.compression_ratio}")
        
        # 模拟压缩结果
        return {
            'tokens': [f"token_{i}" for i in range(100)],  # 模拟压缩tokens
            'original_size': 10000,
            'actual_ratio': compression_ratio or self.compression_ratio,
            'precision': 0.95
        }
    
    def reconstruct(self, tokens):
        """模拟文本重构"""
        return f"Reconstructed text from {len(tokens)} compressed tokens. This is a mock implementation of DeepSeek-OCR text reconstruction."
    
    def get_compressed_images(self, tokens):
        """模拟获取压缩后的图像表示"""
        from PIL import Image
        import numpy as np
        
        # 创建模拟图像
        images = []
        for i in range(min(3, len(tokens) // 30)):  # 模拟每30个token生成一个图像
            # 创建随机图像作为示例
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            images.append(img)
        
        return images if images else [Image.new('RGB', (224, 224), color='white')]


def setup_models():
    """设置模型和数据库连接"""
    print("Setting up models and database...")
    
    # 数据库连接
    db = lancedb.connect("~/hybrid_deepencoder_demo_db")
    
    # 文本嵌入模型
    text_embedding_model = SentenceTransformer("BAAI/bge-base-en", trust_remote_code=True)
    
    # 图像嵌入模型
    image_embedding_model = SentenceTransformer("jinaai/jina-clip-v1", trust_remote_code=True)
    
    # ColPali模型
    try:
        colpali_model, colpali_processor = get_model_colpali("vidore/colpali-v1.3")
        print("ColPali model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load ColPali model: {e}")
        colpali_model, colpali_processor = None, None
    
    # Mock DeepEncoder
    deepencoder_model = MockDeepEncoder(compression_ratio=10)
    
    return {
        'db': db,
        'text_embedding_model': text_embedding_model,
        'image_embedding_model': image_embedding_model,
        'colpali_model': colpali_model,
        'colpali_processor': colpali_processor,
        'deepencoder_model': deepencoder_model
    }


def demo_hybrid_rag(models, data_path):
    """演示HybridDeepEncoderColpaliRAG - DeepEncoder + ColPali 混合RAG"""
    print("\n" + "="*50)
    print("DeepEncoder + ColPali 混合RAG演示")
    print("="*50)
    
    if not models['colpali_model']:
        print("ColPali模型不可用，无法运行混合RAG")
        return None
    
    # 初始化混合RAG
    print("初始化混合RAG系统...")
    hybrid_rag = HybridDeepEncoderColpaliRAG(
        deepencoder_model=models['deepencoder_model'],
        colpali_model=models['colpali_model'],
        colpali_processor=models['colpali_processor'],
        image_embedding_model=models['image_embedding_model'],
        db=models['db'],
        table_name="hybrid_deepencoder_colpali",
        compression_ratio=10,
        overwrite=True
    )
    
    # 索引文档
    print(f"\n正在索引文档: {data_path}")
    start_time = time.time()
    
    try:
        hybrid_rag.index(
            path=data_path,
            recursive=False,
            verbose=True,
            overwrite=True
        )
        index_time = time.time() - start_time
        print(f"✅ 索引完成，耗时: {index_time:.2f}秒")
    except Exception as e:
        print(f"❌ 索引失败: {e}")
        return None
    
    # 交互式搜索
    print("\n" + "="*50)
    print("开始交互式搜索 (输入 'quit' 退出)")
    print("="*50)
    
    while True:
        try:
            query = input("\n请输入查询内容: ").strip()
            
            if query.lower() in ['quit', 'exit', '退出', 'q']:
                print("退出演示")
                break
                
            if not query:
                continue
            
            print(f"\n🔍 搜索: {query}")
            
            # 使用ColPali增强搜索
            start_time = time.time()
            results = hybrid_rag.search(query, k=3, use_colpali=True)
            search_time = time.time() - start_time
            
            print(f"⏱️  搜索完成，耗时: {search_time:.3f}秒")
            print(f"📄 找到 {len(results)} 个相关结果:")
            
            for i, result in enumerate(results, 1):
                print(f"\n--- 结果 {i} ---")
                print(f"📝 内容: {result['text'][:200]}...")
                print(f"🎯 相似度分数: {result['score']:.4f}")
                
                if 'colpali_score' in result:
                    print(f"🔥 ColPali分数: {result['colpali_score']:.4f}")
                    
                if 'compression_stats' in result:
                    stats = result['compression_stats']
                    print(f"📦 压缩比: {stats.get('compression_ratio', 'N/A')}x")
                    print(f"🎯 精度: {stats.get('precision', 'N/A')}")
                        
        except KeyboardInterrupt:
            print("\n\n用户中断，退出演示")
            break
        except Exception as e:
            print(f"❌ 搜索出错: {e}")
    
    return hybrid_rag


def main():
    """主函数 - DeepEncoder + ColPali 混合RAG演示"""
    print("🚀 DeepEncoder + ColPali 混合RAG演示")
    print("=" * 50)
    
    # 数据路径
    data_path = "data"
    
    if not os.path.exists(data_path):
        print(f"❌ 数据目录 {data_path} 不存在")
        print("请在data目录中放入PDF文档后重新运行")
        return
    
    # 检查数据目录是否有文件
    files = [f for f in os.listdir(data_path) if f.lower().endswith('.pdf')]
    if not files:
        print(f"❌ 数据目录 {data_path} 中没有PDF文件")
        print("请在data目录中放入PDF文档后重新运行")
        return
    
    print(f"📁 找到 {len(files)} 个PDF文件: {', '.join(files[:3])}{'...' if len(files) > 3 else ''}")
    
    # 设置模型
    print("\n🔧 正在设置模型...")
    try:
        models = setup_models()
        print("✅ 模型设置完成")
    except Exception as e:
        print(f"❌ 模型设置失败: {e}")
        return
    
    # 运行混合RAG演示
    try:
        hybrid_rag = demo_hybrid_rag(models, data_path)
        
        if hybrid_rag:
            print("\n" + "="*50)
            print("✅ 演示完成!")
            print("="*50)
            print("\n💡 使用说明:")
            print("- 这个演示结合了DeepSeek-OCR的压缩能力和ColPali的视觉理解")
            print("- 支持多模态文档检索，特别适合包含图表、表格的文档")
            print("- ColPali重排序提高检索精度，但会增加搜索时间")
        else:
            print("❌ 演示未能成功运行")
        
    except Exception as e:
        print(f"❌ 演示运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
